#include "gemini-provider.hpp"
#include <algorithm>
#include <array>
#include <ranges>
#include <string_view>
#include <qlogging.h>
#include "services/ai/ai-provider-types.hpp"
#include "services/ai/history-compaction.hpp"

namespace AI {

namespace {

constexpr std::string_view TYPE = "gemini";
constexpr std::string_view BASE_URL = "https://generativelanguage.googleapis.com/v1beta/";
constexpr std::string_view MODEL_PREFIX = "models/";
constexpr std::string_view GENERATE_CONTENT = "generateContent";

// generateContent models that don't answer chats: speech, image and video output, embeddings, Gemma
// (which rejects system instructions and tools)
constexpr auto UNSUPPORTED_MARKERS = std::to_array<std::string_view>({
    "embedding",
    "tts",
    "image",
    "imagen",
    "veo",
    "lyria",
    "aqa",
    "live",
    "native-audio",
    "robotics",
    "computer-use",
    "gemma",
});

constexpr auto LEGACY_PREFIXES = std::to_array<std::string_view>({"gemini-1", "gemini-2"});

bool isLegacy(std::string_view id) {
  return std::ranges::any_of(LEGACY_PREFIXES, [&](auto prefix) { return id.starts_with(prefix); });
}

const ProviderTypeInfo &typeInfo() { return *findProviderType(TYPE); }

} // namespace

GeminiProvider::GeminiProvider(std::string id) : m_id(std::move(id)) {
  m_client.setBaseUrl(QString::fromUtf8(BASE_URL.data(), static_cast<qsizetype>(BASE_URL.size())));
  connect(&m_listWatcher, &decltype(m_listWatcher)::finished, this, &GeminiProvider::handleModels);
  m_listRetry.setSingleShot(true);
  connect(&m_listRetry, &QTimer::timeout, this, &GeminiProvider::start);
}

GeminiProvider::~GeminiProvider() { m_listWatcher.cancel(); }

std::string_view GeminiProvider::type() const { return TYPE; }

std::string GeminiProvider::displayName() const { return std::string(typeInfo().label); }

std::optional<ImageUrl> GeminiProvider::icon() const { return ImageUrl{typeInfo().icon}; }

std::string_view GeminiProvider::description() const { return typeInfo().description; }

void GeminiProvider::configure(const PreferenceValues &values) {
  auto fields = readPreferences<GeminiFields>(values);
  m_webSearch = fields.webSearch;

  if (fields.apiKey == m_apiKey) return;

  m_apiKey = std::move(fields.apiKey);
  m_client.setHeader("x-goog-api-key", QByteArray::fromStdString(m_apiKey));

  if (!m_started) return;

  m_listWatcher.cancel();
  m_listRetry.stop();
  m_listRetryDelay = MIN_LIST_RETRY_DELAY;
  m_models.clear();
  emit modelsUpdated();
  start();
}

void GeminiProvider::start() {
  m_started = true;
  if (m_apiKey.empty()) return;
  m_listWatcher.setFuture(fetchModels());
}

ModelList GeminiProvider::listModels(const ListModelFilters &filters) const {
  return m_models | std::views::filter([&](const Model &model) {
           return !filters.caps || (model.caps & *filters.caps);
         }) |
         std::ranges::to<ModelList>();
}

std::optional<Model> GeminiProvider::findBestModel(Capabilities caps, Preference preference) const {
  const auto usable = [&](const Model &model) { return (model.caps & caps) != 0; };
  const auto marker = preference == Preference::Fast        ? std::optional<std::string_view>{"flash"}
                      : preference == Preference::Reasoning ? std::optional<std::string_view>{"pro"}
                                                            : std::nullopt;

  if (marker) {
    const auto it = std::ranges::find_if(
        m_models, [&](const Model &model) { return usable(model) && model.id.contains(*marker); });
    if (it != m_models.end()) return *it;
  }

  const auto it = std::ranges::find_if(m_models, usable);
  return it == m_models.end() ? std::nullopt : std::optional{*it};
}

std::shared_ptr<AbstractChatCompletionStream>
GeminiProvider::createChatCompletion(std::string_view modelId, const ChatCompletionPayload &payload) {
  Model model{.id = std::string(modelId), .name = std::string(modelId)};
  if (auto it = std::ranges::find(m_models, modelId, &Model::id); it != m_models.end()) model = *it;

  auto compacted = payload;
  compacted.messages = compactHistory(payload.messages);

  auto request = gemini::makeRequest(model, compacted, *m_replayCache,
                                     {.webSearch = m_webSearch, .legacyModel = isLegacy(modelId)});
  return gemini::ChatCompletionStream::makeShared(m_client, std::string(modelId), std::move(request),
                                                  std::move(model), m_replayCache);
}

QFuture<TranscriptionResult> GeminiProvider::transcribe(Audio::Recording, const TranscriptionOptions &) {
  return QtFuture::makeReadyValueFuture<TranscriptionResult>(
      std::unexpected("This provider has no transcription model"));
}

QFuture<Result<ModelList>> GeminiProvider::fetchModels() {
  return m_client.get<gemini::ListModelsResponse>("models?pageSize=1000")
      .then(this, [](Result<gemini::ListModelsResponse> res) -> Result<ModelList> {
        if (!res) return std::unexpected(res.error());

        ModelList models;
        models.reserve(res->models.size());
        for (auto &entry : res->models) {
          if (!std::ranges::contains(entry.supportedGenerationMethods, GENERATE_CONTENT)) continue;

          std::string id = entry.name.starts_with(MODEL_PREFIX) ? entry.name.substr(MODEL_PREFIX.size())
                                                                : std::move(entry.name);
          if (std::ranges::any_of(UNSUPPORTED_MARKERS, [&](auto marker) { return id.contains(marker); }))
            continue;

          Capabilities caps = Capability::Completion | Capability::Vision | Capability::ToolCalling;
          if (entry.thinking.value_or(false)) caps |= Capability::Thinking;

          auto name = entry.displayName.value_or(id);
          models.emplace_back(Model{.id = std::move(id),
                                    .name = std::move(name),
                                    .description = std::move(entry.description),
                                    .caps = caps});
        }
        return models;
      });
}

void GeminiProvider::handleModels() {
  if (m_listWatcher.isCanceled()) return;

  auto res = m_listWatcher.result();
  if (!res) {
    qWarning() << "Failed to fetch models for AI provider" << m_id << ":" << res.error();
    m_listRetry.start(m_listRetryDelay);
    m_listRetryDelay = std::min<std::chrono::seconds>(m_listRetryDelay * 2, MAX_LIST_RETRY_DELAY);
    return;
  }

  m_listRetryDelay = MIN_LIST_RETRY_DELAY;
  m_models = std::move(*res);
  emit modelsUpdated();
}

} // namespace AI
