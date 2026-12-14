import {
  ArrowUp,
  BookOpen,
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
}: {
  children: React.ReactNode;
  send: (question: string) => void;
}) {
  return (
    <section className="welcome">
      <KnowledgeArt />
      <h1>What would you like to know?</h1>
      <p>Your organization&apos;s knowledge, one conversation away.</p>
      {children}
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
    </section>
  );
}

export function Composer({
  value,
  change,
  send,
  busy,
}: {
  value: string;
  change: (value: string) => void;
  send: (q: string) => void;
  busy: boolean;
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
            if (!busy) send(value);
          }
        }}
      />
      <div className="flex items-center justify-between">
        <span className="inline-flex items-center gap-2 text-[13px] text-muted-foreground">
          <BookOpen size={16} />
          Company knowledge
        </span>
        <Button
          type="submit"
          size="icon"
          aria-label="Send question"
          disabled={!value.trim() || busy}
        >
          <ArrowUp size={21} />
        </Button>
      </div>
    </form>
  );
}
