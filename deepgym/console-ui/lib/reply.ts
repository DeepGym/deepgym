/**
 * A model's reply as a trace records it. An API agent records the provider's whole response as
 * JSON (ids, thinking, tool calls and usage too), so a page reads it for what the model wrote,
 * thought and called, and leaves out what only the provider can read: a thinking signature (its
 * check that the thinking is its own) and thinking or reasoning it encrypted, long runs of
 * characters that no reader needs.
 */

/** A JSON object: what a provider's response, and each part of it, is. */
const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

/** A part of a provider's response: an Anthropic block, an OpenAI item, or one of an item's parts. */
interface ReplyPart extends Record<string, unknown> {
  type: string;
  text?: string;
  /** An Anthropic thinking block's thinking. */
  thinking?: string;
  /** What an OpenAI refusal part says. */
  refusal?: string;
  /** The tool an Anthropic `tool_use` block or an OpenAI `function_call` item calls. */
  name?: string;
}

/** A part as a provider writes it: an object that names its type. */
const isPart = (value: unknown): value is ReplyPart => isObject(value) && typeof value.type === 'string';

/** Parts as a provider writes them: objects that each name their type. */
const typed = (parts: unknown): parts is ReplyPart[] => Array.isArray(parts) && parts.every(isPart);

/**
 * `content` read as a provider's whole response: an object whose `content` (Anthropic's blocks) or
 * `output` (OpenAI's items) is a list of typed parts. Null for anything else, as for a model's own
 * text that is JSON.
 */
function providerReply(content: string): Record<string, unknown> | null {
  let reply: unknown;
  try {
    reply = JSON.parse(content);
  } catch {
    return null;
  }
  return isObject(reply) && (typed(reply.content) || typed(reply.output)) ? reply : null;
}

/** What the model said in one assistant message. */
interface ModelReply {
  /**
   * What it wrote, a line per part, a refusal's words included (an OpenAI refusal part, or why an
   * Anthropic response was refused); '' for a reply without text.
   */
  text: string;
  /**
   * The thinking the provider returned with it (Anthropic's thinking blocks, OpenAI's reasoning
   * summary), a paragraph per block; '' when it returned none.
   */
  thinking: string;
  /** The tools it called, in order; an OpenAI computer call's is `computer`. */
  calls: string[];
}

/** Which field of a part holds what the model wrote, by the part's type. */
const WROTE: Partial<Record<string, 'text' | 'refusal'>> = {
  text: 'text',
  output_text: 'text',
  refusal: 'refusal',
};
/** Which field of a part holds what the model thought, by the part's type. */
const THOUGHT: Partial<Record<string, 'thinking' | 'text'>> = { thinking: 'thinking', summary_text: 'text' };

/** The trimmed words of each part that `fields` names a field for, in order. */
const wordsOf = (parts: ReplyPart[], fields: Partial<Record<string, 'text' | 'thinking' | 'refusal'>>) =>
  parts.flatMap((part) => {
    const field = fields[part.type];
    const words = field && part[field]?.trim();
    return words ? [words] : [];
  });

/** Why an Anthropic response was refused, as its `stop_details` explain; none for any other reply. */
function whyRefused({ stop_details: details }: Record<string, unknown>): string[] {
  const why = isObject(details) && typeof details.explanation === 'string' ? details.explanation.trim() : '';
  return why ? [why] : [];
}

/** The tool a part calls: none for a part that calls nothing. */
function called({ type, name }: ReplyPart): string[] {
  if (type === 'computer_call') return ['computer'];
  return (type === 'tool_use' || type === 'function_call') && name ? [name] : [];
}

/**
 * What the model said in an assistant message: a provider's response is read for its text,
 * thinking and tool calls alone, and any other content is the text itself.
 */
export function readReply(content: string): ModelReply {
  const reply = providerReply(content);
  if (!reply) return { text: content.trim(), thinking: '', calls: [] };
  const blocks = typed(reply.content) ? reply.content : [];
  const items = typed(reply.output) ? reply.output : [];
  const inner = (type: string, field: 'content' | 'summary') =>
    items.flatMap((item) => {
      const parts = item[field];
      return item.type === type && typed(parts) ? parts : [];
    });
  return {
    text: [...wordsOf([...blocks, ...inner('message', 'content')], WROTE), ...whyRefused(reply)].join('\n'),
    thinking: wordsOf([...blocks, ...inner('reasoning', 'summary')], THOUGHT).join('\n\n'),
    calls: [...blocks, ...items].flatMap(called),
  };
}

/** What a page shows in place of what only the provider can read. */
const LEFT_OUT = '(left out)';

/**
 * The field that only the provider can read, by the type of the part that holds it: an Anthropic
 * thinking block's signature, the encrypted thinking of a redacted block, and the encrypted
 * reasoning of an OpenAI reasoning item.
 */
const SEALED: Partial<Record<string, string>> = {
  thinking: 'signature',
  redacted_thinking: 'data',
  reasoning: 'encrypted_content',
};

/** The field of `part` that only the provider can read (`SEALED`), when it holds one. */
function sealedField(part: ReplyPart): string | undefined {
  const field = SEALED[part.type];
  return field !== undefined && typeof part[field] === 'string' ? field : undefined;
}

/**
 * A `JSON.stringify` replacer that leaves out each sealed field, at any depth, as API agents and
 * Claude Code record them, and also in a message that holds a whole response as text.
 */
function leaveSealedOut(key: string, value: unknown): unknown {
  if (isPart(value)) {
    const field = sealedField(value);
    if (field) return { ...value, [field]: LEFT_OUT };
  }
  if (key === 'content' && typeof value === 'string') {
    const reply = providerReply(value);
    const parts = [reply?.content, reply?.output].flatMap((list) => (typed(list) ? list : []));
    // Written anew only for a part to leave out: otherwise the step shows as recorded.
    if (reply && parts.some(sealedField)) return JSON.stringify(reply, leaveSealedOut);
  }
  return value;
}

/** `value` as JSON, indented by `space`, with `LEFT_OUT` for each field only the provider can read. */
export const shownJson = (value: unknown, space?: number): string =>
  JSON.stringify(value, leaveSealedOut, space);
