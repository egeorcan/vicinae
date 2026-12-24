#include "gemini-chat-completion.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <format>
#include <iterator>
#include <map>
#include <ranges>
#include <set>
#include <glaze/json/generic.hpp>
#include <glaze/json/read.hpp>
#include <glaze/json/write.hpp>
#include <QStringList>
#include <QUrl>
#include <QUuid>
#include <qlogging.h>
#include "common/enumerate.hpp"
#include "common/json.hpp"
#include "common/qt.hpp"

namespace AI::gemini {

namespace {

// Documented by Google for history whose signatures were lost, such as a conversation restored from disk.
constexpr std::string_view SKIP_SIGNATURE = "skip_thought_signature_validator";
constexpr std::string_view LOCAL_CALL_PREFIX = "local-";
constexpr std::string_view EMPTY_OBJECT = "{}";
constexpr std::string_view UNKNOWN_FUNCTION = "unknown";

constexpr auto COMPLETE_FINISH_REASONS = std::to_array<std::string_view>({"STOP", "MAX_TOKENS"});

glz::raw_json rawJson(std::string json) {
  glz::raw_json raw;
  raw.str = std::move(json);
  return raw;
}

template <typename T> glz::raw_json toRaw(const T &value) {
  std::string buffer;
  if (auto const error = glz::write<JsonWriteOptions{}>(value, buffer)) {
    qWarning() << "Failed to serialize Gemini request part" << glz::format_error(error);
    return rawJson(std::string(EMPTY_OBJECT));
  }
  return rawJson(std::move(buffer));
}

glz::raw_json textPart(std::string text) { return toRaw(Part{.text = std::move(text)}); }

std::optional<std::string> thinkingLevel(ThinkingMode mode) {
  switch (mode) {
  case ThinkingMode::None:
  case ThinkingMode::Low:
    return "low";
  case ThinkingMode::Medium:
    return std::nullopt;
  case ThinkingMode::High:
    return "high";
  }
  return std::nullopt;
}

std::vector<glz::raw_json> userParts(const ChatMessage &message) {
  std::vector<glz::raw_json> parts;
  parts.reserve(message.parts.size());

  for (const auto &part : message.parts) {
    if (const auto *p = std::get_if<TextPart>(&part)) {
      if (!p->text.empty()) parts.emplace_back(textPart(p->text));
    } else if (const auto *p = std::get_if<ImagePart>(&part)) {
      parts.emplace_back(
          toRaw(Part{.inlineData = InlineData{.mimeType = p->mimeType, .data = p->base64.toStdString()}}));
    } else if (const auto *p = std::get_if<ResourcePart>(&part)) {
      parts.emplace_back(textPart(p->describe()));
    }
  }

  return parts;
}

std::string blankToEmptyObject(std::string_view json) {
  const auto blank =
      std::ranges::all_of(json, [](char c) { return std::isspace(static_cast<unsigned char>(c)); });
  return blank ? std::string(EMPTY_OBJECT) : std::string(json);
}

} // namespace

void ReplayCache::store(std::string key, std::vector<glz::raw_json> parts) {
  if (m_entries.size() >= CAPACITY) m_entries.pop_front();
  m_entries.emplace_back(std::move(key), std::move(parts));
}

const std::vector<glz::raw_json> *ReplayCache::find(std::string_view key) const {
  const auto it = std::ranges::find_if(m_entries, [&](const auto &entry) { return entry.first == key; });
  return it == m_entries.end() ? nullptr : &it->second;
}

Request makeRequest(const Model &model, const ChatCompletionPayload &payload, const ReplayCache &cache,
                    const RequestOptions &options) {
  Request request;
  request.contents.reserve(payload.messages.size());

  std::string system;
  std::map<std::string, std::string, std::less<>> callNames;
  // Calls replayed exactly as Gemini sent them, without the id we made up for them.
  std::set<std::string, std::less<>> replayedLocalCalls;

  const auto append = [&](std::string_view role, std::vector<glz::raw_json> parts) {
    if (parts.empty()) return;
    if (!request.contents.empty() && request.contents.back().role == role) {
      auto &target = request.contents.back().parts;
      target.reserve(target.size() + parts.size());
      std::ranges::move(parts, std::back_inserter(target));
      return;
    }
    request.contents.emplace_back(Content{.role = std::string(role), .parts = std::move(parts)});
  };

  const auto modelParts = [&](const ChatMessage &message) {
    const ToolCallPart *firstCall = nullptr;
    for (const auto &part : message.parts) {
      if (const auto *call = std::get_if<ToolCallPart>(&part)) {
        callNames.insert_or_assign(call->id, call->name);
        if (!firstCall) firstCall = call;
      }
    }

    if (firstCall) {
      if (const auto *cached = cache.find(firstCall->id)) {
        for (const auto &part : message.parts) {
          const auto *call = std::get_if<ToolCallPart>(&part);
          if (call && call->id.starts_with(LOCAL_CALL_PREFIX)) replayedLocalCalls.insert(call->id);
        }
        return *cached;
      }
    }

    std::vector<glz::raw_json> parts;
    parts.reserve(message.parts.size());
    bool signedCall = false;

    for (const auto &part : message.parts) {
      if (const auto *p = std::get_if<TextPart>(&part)) {
        if (!p->text.empty()) parts.emplace_back(textPart(p->text));
      } else if (const auto *p = std::get_if<ImagePart>(&part)) {
        parts.emplace_back(textPart(std::format("\n(image: {})\n", p->path.value_or(p->mimeType))));
      } else if (const auto *p = std::get_if<ResourcePart>(&part)) {
        parts.emplace_back(textPart(p->describe()));
      } else if (const auto *p = std::get_if<ToolCallPart>(&part)) {
        Part call{.functionCall = FunctionCall{
                      .id = p->id, .name = p->name, .args = rawJson(blankToEmptyObject(p->arguments))}};
        if (!options.legacyModel && !std::exchange(signedCall, true))
          call.thoughtSignature = std::string(SKIP_SIGNATURE);
        parts.emplace_back(toRaw(call));
      }
    }

    return parts;
  };

  const auto toolParts = [&](const ChatMessage &message) {
    std::vector<glz::raw_json> parts;
    parts.reserve(message.parts.size());

    for (const auto &part : message.parts) {
      const auto *result = std::get_if<ToolResultPart>(&part);
      if (!result) continue;

      const auto name = callNames.find(result->callId);
      parts.emplace_back(
          toRaw(Part{.functionResponse = FunctionResponse{
                         .id = replayedLocalCalls.contains(result->callId) ? std::nullopt
                                                                           : std::optional{result->callId},
                         .name = name != callNames.end() ? name->second : std::string(UNKNOWN_FUNCTION),
                         .response = {.result = result->content},
                     }}));
    }

    return parts;
  };

  for (const auto &message : payload.messages) {
    switch (message.role) {
    case ChatRole::System:
      if (!system.empty()) system += "\n\n";
      system += message.text();
      break;
    case ChatRole::User:
      append("user", userParts(message));
      break;
    case ChatRole::Assistant:
      append("model", modelParts(message));
      break;
    case ChatRole::Tool:
      append("user", toolParts(message));
      break;
    }
  }

  if (!system.empty()) request.systemInstruction = Content{.parts = {textPart(std::move(system))}};

  std::vector<FunctionDeclaration> functions;
  functions.reserve(payload.tools.size());
  for (auto *tool : payload.tools) {
    auto schema = tool->toolSchema();
    functions.emplace_back(FunctionDeclaration{
        .name = std::move(schema.function.name),
        .description = std::move(schema.function.description),
        .parametersJsonSchema = std::move(schema.function.parameters),
    });
  }

  const bool sendFunctions = !functions.empty() && !(options.webSearch && options.legacyModel);
  if (options.webSearch || sendFunctions) request.tools.emplace();
  if (options.webSearch)
    request.tools->emplace_back(Tool{.googleSearch = rawJson(std::string(EMPTY_OBJECT))});
  if (sendFunctions) request.tools->emplace_back(Tool{.functionDeclarations = std::move(functions)});

  if (options.webSearch && !options.legacyModel) {
    request.toolConfig = ToolConfig{.includeServerSideToolInvocations = true};
    // the only mode Gemini accepts when its own tools run alongside ours
    if (sendFunctions)
      request.toolConfig->functionCallingConfig = ToolConfig::FunctionCallingConfig{"VALIDATED"};
  }

  request.generationConfig.maxOutputTokens = payload.maxOutputTokens;
  if (model.caps & Capability::Thinking) {
    request.generationConfig.thinkingConfig = ThinkingConfig{
        .includeThoughts = true,
        .thinkingLevel = options.legacyModel ? std::nullopt : thinkingLevel(payload.thinking),
    };
  }

  return request;
}

std::shared_ptr<ChatCompletionStream> ChatCompletionStream::makeShared(http::Client client,
                                                                       std::string modelId, Request request,
                                                                       Model model,
                                                                       std::shared_ptr<ReplayCache> cache) {
  return std::shared_ptr<ChatCompletionStream>(new ChatCompletionStream(std::move(client), std::move(modelId),
                                                                        std::move(request), std::move(model),
                                                                        std::move(cache)),
                                               QObjectDeleter{});
}

ChatCompletionStream::ChatCompletionStream(http::Client client, std::string modelId, Request request,
                                           Model model, std::shared_ptr<ReplayCache> cache)
    : m_client(std::move(client)), m_modelId(std::move(modelId)), m_request(std::move(request)),
      m_cache(std::move(cache)) {
  setModel(std::move(model));
}

bool ChatCompletionStream::start() {
  const auto url = QString::fromStdString(std::format("models/{}:streamGenerateContent?alt=sse", m_modelId));
  m_eventSource = m_client.postEventSource(url, m_request);
  if (!m_eventSource) return false;

  m_eventSource->setParent(this);
  connect(m_eventSource, &http::EventSource::dataReceived, this,
          [this](const QString &, QByteArrayView data) { handleData(data); });
  connect(m_eventSource, &http::EventSource::finished, this, &ChatCompletionStream::handleFinished);
  connect(m_eventSource, &http::EventSource::errorOccurred, this,
          [this](const QString &reason, const QByteArray &body) {
            m_failed = true;
            emit errorOccurred(describeError(reason.toStdString(), body));
          });
  return true;
}

bool ChatCompletionStream::abort() {
  if (m_eventSource) m_eventSource->abort();
  return true;
}

void ChatCompletionStream::handleData(QByteArrayView data) {
  if (m_failed) return;

  StreamChunk chunk;
  const std::string json(data.data(), static_cast<std::size_t>(data.size()));

  if (auto const error = glz::read<glz::opts{.error_on_unknown_keys = false}>(chunk, json)) {
    qWarning() << "Failed to parse Gemini response chunk" << glz::format_error(error, json);
    m_failed = true;
    emit errorOccurred(glz::format_error(error));
    return;
  }

  if (chunk.error) {
    m_failed = true;
    emit errorOccurred(chunk.error->message.value_or(tr("Gemini returned an error.").toStdString()));
    return;
  }

  if (chunk.usageMetadata && !chunk.candidates.empty() && chunk.candidates.front().finishReason) {
    const auto &usage = *chunk.usageMetadata;
    qInfo().nospace() << "AI usage: model=" << m_modelId << " input=" << usage.promptTokenCount.value_or(0)
                      << " cached=" << usage.cachedContentTokenCount.value_or(0)
                      << " output=" << usage.candidatesTokenCount.value_or(0)
                      << " thoughts=" << usage.thoughtsTokenCount.value_or(0);
  }

  if (chunk.promptFeedback && chunk.promptFeedback->blockReason)
    m_blockReason = chunk.promptFeedback->blockReason;

  if (chunk.candidates.empty()) return;

  const auto &candidate = chunk.candidates.front();
  if (candidate.content) {
    for (const auto &part : candidate.content->parts) {
      handlePart(part);
    }
  }
  if (candidate.groundingMetadata) handleGrounding(*candidate.groundingMetadata);
  if (candidate.finishReason) m_finishReason = candidate.finishReason;
}

void ChatCompletionStream::handlePart(const glz::raw_json &raw) {
  Part part;
  if (auto const error = glz::read<glz::opts{.error_on_unknown_keys = false}>(part, raw.str)) {
    qWarning() << "Failed to parse Gemini response part" << glz::format_error(error, raw.str);
    flushText();
    m_replayParts.emplace_back(raw);
    return;
  }

  if (part.functionCall) {
    flushText();
    emit activityChanged(ResponseActivity::PreparingTool);
    auto id = part.functionCall->id.value_or(std::format(
        "{}{}", LOCAL_CALL_PREFIX, QUuid::createUuid().toString(QUuid::WithoutBraces).toStdString()));
    m_toolCalls.emplace_back(ToolCallPart{.id = std::move(id),
                                          .name = std::move(part.functionCall->name),
                                          .arguments = blankToEmptyObject(part.functionCall->args.str)});
    m_replayParts.emplace_back(raw);
    return;
  }

  const bool thought = part.thought.value_or(false);

  if (part.text) {
    if (thought) {
      emit activityChanged(ResponseActivity::Thinking);
    } else if (!part.text->empty()) {
      m_producedText = true;
      emit dataAdded(*part.text);
    }

    // a stream splits one part into many, keep them whole for the replay
    if (m_pendingText && (m_pendingText->thought != thought || m_pendingText->signature)) flushText();
    if (!m_pendingText) m_pendingText = PendingText{.thought = thought};
    m_pendingText->text += *part.text;
    if (part.thoughtSignature) m_pendingText->signature = std::move(part.thoughtSignature);
    return;
  }

  if (part.inlineData && !thought) {
    m_producedText = true;
    emit imageAdded(ImagePart{.mimeType = part.inlineData->mimeType,
                              .base64 = QByteArray::fromStdString(part.inlineData->data)});
  }

  flushText();
  m_replayParts.emplace_back(raw);
}

void ChatCompletionStream::handleGrounding(const GroundingMetadata &metadata) {
  if (metadata.webSearchQueries) {
    for (const auto &query : *metadata.webSearchQueries) {
      if (!query.empty() && !std::ranges::contains(m_queries, query)) m_queries.emplace_back(query);
    }
  }

  if (!metadata.groundingChunks) return;

  for (const auto &chunk : *metadata.groundingChunks) {
    if (!chunk.web || !chunk.web->uri || chunk.web->uri->empty()) continue;
    if (std::ranges::contains(m_sources, *chunk.web->uri, &Source::uri)) continue;
    m_sources.emplace_back(
        Source{.uri = *chunk.web->uri, .title = chunk.web->title.value_or(*chunk.web->uri)});
  }
}

void ChatCompletionStream::flushText() {
  if (!m_pendingText) return;
  auto pending = std::move(*m_pendingText);
  m_pendingText.reset();
  if (pending.text.empty() && !pending.signature) return;

  Part part{.text = std::move(pending.text), .thoughtSignature = std::move(pending.signature)};
  if (pending.thought) part.thought = true;
  m_replayParts.emplace_back(toRaw(part));
}

void ChatCompletionStream::handleFinished() {
  if (m_failed) {
    emit finished();
    return;
  }

  flushText();

  if (!m_toolCalls.empty()) {
    m_cache->store(m_toolCalls.front().id, std::exchange(m_replayParts, {}));
    for (const auto &call : m_toolCalls) {
      emit toolCallRequested(call);
    }
  } else if (!m_producedText && m_blockReason) {
    emit errorOccurred(
        tr("Gemini blocked the request (%1).").arg(QString::fromStdString(*m_blockReason)).toStdString());
  } else if (!m_producedText && m_finishReason &&
             !std::ranges::contains(COMPLETE_FINISH_REASONS, std::string_view(*m_finishReason))) {
    emit errorOccurred(tr("Gemini stopped without answering (%1).")
                           .arg(QString::fromStdString(*m_finishReason))
                           .toStdString());
  } else if (!m_sources.empty()) {
    emit dataAdded(formatSources());
  }

  emit finished();
}

std::string ChatCompletionStream::formatSources() const {
  const auto label = [](std::string_view text) {
    std::string escaped;
    escaped.reserve(text.size());
    for (const char c : text) {
      if (c == '[' || c == ']' || c == '\\') escaped += '\\';
      escaped += c == '\n' ? ' ' : c;
    }
    return escaped;
  };
  const auto link = [](std::string_view uri) {
    std::string escaped;
    escaped.reserve(uri.size());
    for (const char c : uri) {
      if (c == ' ')
        escaped += "%20";
      else if (c == '(')
        escaped += "%28";
      else if (c == ')')
        escaped += "%29";
      else
        escaped += c;
    }
    return escaped;
  };

  std::string text = std::format("\n\n**{}**\n\n", tr("Sources").toStdString());
  for (const auto &[index, source] : vicinae::enumerate(m_sources)) {
    text += std::format("{}. [{}]({})\n", index + 1, label(source.title), link(source.uri));
  }

  if (!m_queries.empty()) {
    QStringList searches;
    searches.reserve(static_cast<qsizetype>(m_queries.size()));
    for (const auto &query : m_queries) {
      const auto encoded = QUrl::toPercentEncoding(QString::fromStdString(query)).toStdString();
      searches.append(QString::fromStdString(
          std::format("[{}](https://www.google.com/search?q={})", label(query), encoded)));
    }
    text += std::format("\n{}\n", tr("Searched Google for %1").arg(searches.join(", ")).toStdString());
  }

  return text;
}

std::string ChatCompletionStream::describeError(std::string reason, const QByteArray &body) {
  glz::generic payload;
  const std::string json(body.constData(), static_cast<std::size_t>(body.size()));

  if (!glz::read_json(payload, json)) {
    // streaming errors come wrapped in an array
    const glz::generic *object = &payload;
    if (payload.is_array() && !payload.get_array().empty()) object = &payload.get_array().front();

    if (object->is_object()) {
      const auto &fields = object->get_object();
      if (auto it = fields.find("error"); it != fields.end() && it->second.is_object()) {
        const auto &error = it->second.get_object();
        if (auto message = error.find("message"); message != error.end() && message->second.is_string()) {
          return message->second.get_string();
        }
      }
    }
  }

  if (!body.trimmed().isEmpty()) reason.append(": ").append(body.trimmed().constData());
  return reason;
}

} // namespace AI::gemini
