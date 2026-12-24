#pragma once
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <QTimer>
#include <qfuture.h>
#include "internal/http-client.hpp"
#include "services/ai/ai-provider.hpp"
#include "services/ai/gemini/gemini-chat-completion.hpp"

namespace AI {

namespace gemini {

struct ListModelsResponse {
  struct Entry {
    std::string name;
    std::optional<std::string> displayName;
    std::optional<std::string> description;
    std::vector<std::string> supportedGenerationMethods;
    std::optional<bool> thinking;
  };

  std::vector<Entry> models;
};

} // namespace gemini

/**
 * Talks to the native Gemini API rather than its OpenAI-compatible endpoint, which has no way to enable
 * Grounding with Google Search or to return thought signatures.
 */
class GeminiProvider : public AbstractProvider {
  Q_OBJECT

public:
  explicit GeminiProvider(std::string id);
  ~GeminiProvider() override;

  std::string id() const override { return m_id; }
  std::string_view type() const override;
  std::string displayName() const override;
  std::optional<ImageUrl> icon() const override;
  std::string_view description() const override;

  void configure(const PreferenceValues &fields) override;
  void start() override;

  ModelList listModels(const ListModelFilters &filters = {}) const override;
  std::optional<Model> findBestModel(Capabilities caps,
                                     Preference preference = Preference::None) const override;

  std::shared_ptr<AbstractChatCompletionStream>
  createChatCompletion(std::string_view modelId, const ChatCompletionPayload &payload) override;
  QFuture<TranscriptionResult> transcribe(Audio::Recording recording,
                                          const TranscriptionOptions &opts = {}) override;

private:
  static constexpr auto MIN_LIST_RETRY_DELAY = std::chrono::seconds(15);
  static constexpr auto MAX_LIST_RETRY_DELAY = std::chrono::minutes(5);

  QFuture<Result<ModelList>> fetchModels();
  void handleModels();

  std::string m_id;
  http::Client m_client;
  http::Client::Watcher<Result<ModelList>> m_listWatcher;
  std::shared_ptr<gemini::ReplayCache> m_replayCache = std::make_shared<gemini::ReplayCache>();
  ModelList m_models;
  std::string m_apiKey;
  bool m_webSearch = true;
  QTimer m_listRetry;
  std::chrono::seconds m_listRetryDelay = MIN_LIST_RETRY_DELAY;
  bool m_started = false;
};

} // namespace AI
