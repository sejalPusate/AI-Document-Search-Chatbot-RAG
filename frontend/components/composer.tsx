import {
  ArrowUp,
  Square,
  CalendarDays,
  House,
  ReceiptText,
  ShieldCheck,
} from "lucide-react";
import { Button } from "./ui/button";
import { KnowledgeArt } from "./brand";

const suggestions = [
  [CalendarDays, "How much annual leave do I get?"],
  [House, "What’s our remote work policy?"],
  [ReceiptText, "How do I claim expenses?"],
  [ShieldCheck, "What are our IT security rules?"],
] as const;

export function Welcome({
  send,
  children,
  suggestions: show,
}: {
  children: React.ReactNode;
  suggestions: boolean;
  send: (question: string) => void;
}) {
  return (
    <section className="welcome">
      <KnowledgeArt />
      <h1>What would you like to know?</h1>
      <p>Your organization&apos;s knowledge, one conversation away.</p>
      {children}
      {show && (
        <div className="suggestions">
          {suggestions.map(([Icon, question]) => (
            <Button
              key={question}
              variant="outline"
              className="suggestion"
              onClick={() => send(question)}
            >
              <span>
                <Icon size={18} strokeWidth={1.8} />
              </span>
              {question}
            </Button>
          ))}
        </div>
      )}
    </section>
  );
}

export function Composer({
  value,
  change,
  send,
  busy,
  wait,
  scope,
  cancel,
  disabled,
}: {
  value: string;
  change: (value: string) => void;
  send: (q: string) => void;
  busy: boolean;
  wait: number;
  scope: React.ReactNode;
  cancel: () => void;
  disabled: boolean;
}) {
  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        send(value);
      }}
    >
      <textarea
        id="question"
        rows={1}
        disabled={disabled}
        value={value}
        aria-label="Ask Knowvia AI"
        placeholder="Ask a question about your documents…"
        onChange={(event) => change(event.target.value)}
        onKeyDown={(event) => {
          if (
            event.key === "Enter" &&
            !event.shiftKey &&
            !event.nativeEvent.isComposing
          ) {
            event.preventDefault();
            if (!busy && !wait) send(value);
          }
        }}
      />
      <div className="flex items-center justify-between">
        {scope}
        {wait > 0 && (
          <span className="ml-auto mr-2 text-xs text-muted-foreground">
            Retry in {wait}s
          </span>
        )}
        {busy ? (
          <Button
            type="button"
            size="icon"
            aria-label="Stop waiting"
            onClick={cancel}
          >
            <Square size={16} />
          </Button>
        ) : (
          <Button
            type="submit"
            size="icon"
            aria-label="Send question"
            disabled={!value.trim() || disabled || wait > 0}
          >
            <ArrowUp size={21} />
          </Button>
        )}
      </div>
    </form>
  );
}
