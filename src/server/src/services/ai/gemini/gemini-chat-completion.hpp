#pragma once
#include <cstddef>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <glaze/core/common.hpp>
#include "internal/http-client.hpp"
#include "services/ai/ai-provider.hpp"

namespace AI::gemini {

struct InlineData {
  std::string mimeType;
  std::string data;
};

struct FunctionCall {
  std::optional<std::string> id;
  std::string name;
  glz::raw_json args;
};

struct FunctionResponse {
  struct Body {
    std::string result;
  };

  std::optional<std::string> id;
  std::string name;
  Body response;
};

struct Part {
  std::optional<std::string> text;
  std::optional<bool> thought;
  std::optional<InlineData> inlineData;
  std::optional<FunctionCall> functionCall;
  std::optional<FunctionResponse> functionResponse;
  std::optional<std::string> thoughtSignature;
};

/**
 * Parts are kept as raw JSON so that what the model returned can be sent back untouched, as Gemini requires
 * for thought signatures and server-side tool invocations.
 */
struct Content {
  std::optional<std::string> role;
  std::vector<glz::raw_json> parts;
};

struct FunctionDeclaration {
  std::string name;
  std::string description;
  glz::raw_json parametersJsonSchema;
};

struct Tool {
  std::optional<glz::raw_json> googleSearch;
  std::optional<std::vector<FunctionDeclaration>> functionDeclarations;
};

struct ToolConfig {
  struct FunctionCallingConfig {
    std::string mode;
  };

  std::optional<FunctionCallingConfig> functionCallingConfig;
  std::optional<bool> includeServerSideToolInvocations;
};

struct ThinkingConfig {
  std::optional<bool> includeThoughts;
  std::optional<std::string> thinkingLevel;
};

struct GenerationConfig {
  std::optional<int> maxOutputTokens;
  std::optional<ThinkingConfig> thinkingConfig;
};

struct Request {
  std::vector<Content> contents;
  std::optional<Content> systemInstruction;
  std::optional<std::vector<Tool>> tools;
  std::optional<ToolConfig> toolConfig;
  GenerationConfig generationConfig;
};

struct ErrorBody {
  std::optional<int> code;
  std::optional<std::string> message;
  std::optional<std::string> status;
};

struct GroundingMetadata {
  struct Chunk {
    struct Web {
      std::optional<std::string> uri;
      std::optional<std::string> title;
    };
    std::optional<Web> web;
  };

  std::optional<std::vector<std::string>> webSearchQueries;
  std::optional<std::vector<Chunk>> groundingChunks;
};

struct StreamChunk {
  struct Candidate {
    struct Content {
      std::vector<glz::raw_json> parts;
    };

    std::optional<Content> content;
    std::optional<std::string> finishReason;
    std::optional<GroundingMetadata> groundingMetadata;
  };

  struct PromptFeedback {
    std::optional<std::string> blockReason;
  };

  struct UsageMetadata {
    std::optional<int> promptTokenCount;
    std::optional<int> cachedContentTokenCount;
    std::optional<int> candidatesTokenCount;
    std::optional<int> thoughtsTokenCount;
  };

  std::vector<Candidate> candidates;
  std::optional<PromptFeedback> promptFeedback;
  std::optional<UsageMetadata> usageMetadata;
  std::optional<ErrorBody> error;
};

/**
 * The parts of model responses that ended in function calls, keyed by the id of their first call. Gemini 3
 * rejects a follow-up request unless those parts come back exactly as they were sent, signatures included,
 * and the generic chat history has no room for them.
 */
class ReplayCache {
public:
  void store(std::string key, std::vector<glz::raw_json> parts);
  const std::vector<glz::raw_json> *find(std::string_view key) const;

private:
  static constexpr std::size_t CAPACITY = 64;

  std::deque<std::pair<std::string, std::vector<glz::raw_json>>> m_entries;
};

struct RequestOptions {
  bool webSearch = false;
  // Gemini 1.x and 2.x can't use Google Search and functions in the same request.
  bool legacyModel = false;
};

Request makeRequest(const Model &model, const ChatCompletionPayload &payload, const ReplayCache &cache,
                    const RequestOptions &options);

class ChatCompletionStream : public AbstractChatCompletionStream {
  Q_OBJECT

public:
  static std::shared_ptr<ChatCompletionStream> makeShared(http::Client client, std::string modelId,
                                                          Request request, Model model,
                                                          std::shared_ptr<ReplayCache> cache);

  bool start() override;
  bool abort() override;

private:
  struct Source {
    std::string uri;
    std::string title;
  };

  struct PendingText {
    std::string text;
    bool thought = false;
    std::optional<std::string> signature;
  };

  ChatCompletionStream(http::Client client, std::string modelId, Request request, Model model,
                       std::shared_ptr<ReplayCache> cache);

  void handleData(QByteArrayView data);
  void handlePart(const glz::raw_json &raw);
  void handleGrounding(const GroundingMetadata &metadata);
  void handleFinished();
  void flushText();
  std::string formatSources() const;
  static std::string describeError(std::string reason, const QByteArray &body);

  http::Client m_client;
  std::string m_modelId;
  Request m_request;
  std::shared_ptr<ReplayCache> m_cache;
  http::EventSource *m_eventSource = nullptr;

  std::vector<glz::raw_json> m_replayParts;
  std::optional<PendingText> m_pendingText;
  std::vector<ToolCallPart> m_toolCalls;
  std::vector<Source> m_sources;
  std::vector<std::string> m_queries;
  std::optional<std::string> m_finishReason;
  std::optional<std::string> m_blockReason;
  bool m_producedText = false;
  bool m_failed = false;
};

} // namespace AI::gemini
