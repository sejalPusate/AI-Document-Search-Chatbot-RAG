import { useState, useRef } from "react";
import Markdown from "react-markdown";
import {
  Check,
  ChevronDown,
  Copy,
  FileText,
  Info,
  LoaderCircle,
  RotateCcw,
} from "lucide-react";
import type { AskResponse, Citation } from "@/lib/ask";
import { Button } from "./ui/button";
import { Mark } from "./brand";

export interface Turn {
  question: string;
  requestId: string;
  response?: AskResponse;
  failed?: string;
  limited?: boolean;
  documentId?: number;
}

export function UserMessage({ question }: { question: string }) {
  return (
    <div className="user-message">
      <span className="sr-only">You asked </span>
      {question}
    </div>
  );
}

function Evidence({
  citation,
  open,
  toggle,
}: {
  citation: Citation;
  open: boolean;
  toggle: () => void;
}) {
  return (
    <div className="rounded-xl border bg-card">
      <button
        type="button"
        aria-expanded={open}
        onClick={toggle}
        className="flex w-full items-center gap-2 rounded-xl p-3 text-left text-sm"
      >
        <span className="ref">{citation.citation_id}</span>
        <FileText size={16} className="shrink-0" />
        <span className="min-w-0 flex-1 break-words font-medium">
          {citation.filename}
        </span>
        {citation.page_number !== null && (
          <span className="text-muted-foreground">
            Page {citation.page_number}
          </span>
        )}
        <ChevronDown size={16} className={open ? "rotate-180" : ""} />
      </button>
      {open && (
        <blockquote className="mx-4 mb-4 border-l-2 border-primary pl-3 text-sm leading-relaxed text-muted-foreground">
          {citation.excerpt}
        </blockquote>
      )}
    </div>
  );
}

function Answer({ response }: { response: AskResponse }) {
  const [open, setOpen] = useState<number | null>(null);
  const [copy, setCopy] = useState("");
  const sources = useRef<HTMLDivElement>(null);
  if (response.citation_status !== "cited") {
    const reasons = {
      missing: "The response was withheld because it lacked citations.",
      unsupported:
        "The response referenced a source outside the supplied evidence.",
      malformed:
        "The response was withheld because its citations were incorrectly formatted.",
      insufficient: response.answer,
    };
    return (
      <p className="flex items-start gap-2">
        <Info className="mt-1 shrink-0" size={17} />
        {reasons[response.citation_status]}
      </p>
    );
  }
  const { answer, citations } = response;
  // Only generated numeric links are actionable. Raw HTML, images and external links stay disabled.
  const markdown = answer.replace(/\[(\d+)\]/g, "[$1](#source-$1)");
  return (
    <>
      <div className="markdown">
        <Markdown
          skipHtml
          allowedElements={[
            "p",
            "strong",
            "em",
            "ul",
            "ol",
            "li",
            "code",
            "pre",
            "blockquote",
            "a",
            "br",
            "h2",
            "h3",
          ]}
          unwrapDisallowed
          components={{
            a: ({ href, children }) => {
              const id = citations.find(
                (c) => href === "#source-" + c.citation_id,
              )?.citation_id;
              return id ? (
                <button
                  className="ref"
                  aria-label={"Show source " + id}
                  onClick={() => {
                    setOpen(id);
                    sources.current
                      ?.querySelectorAll("button")
                      [
                        citations.findIndex((c) => c.citation_id === id)
                      ]?.focus();
                  }}
                >
                  {id}
                </button>
              ) : (
                <>{children}</>
              );
            },
          }}
        >
          {markdown}
        </Markdown>
      </div>
      <div ref={sources} className="mt-4 grid gap-2">
        <h3 className="text-xs font-medium text-muted-foreground">Sources</h3>
        {citations.map((c) => (
          <Evidence
            key={c.citation_id}
            citation={c}
            open={open === c.citation_id}
            toggle={() =>
              setOpen(open === c.citation_id ? null : c.citation_id)
            }
          />
        ))}
      </div>
      <Button
        variant="ghost"
        size="sm"
        className="mt-2 -ml-2 text-xs"
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(answer);
            setCopy("Copied");
          } catch {
            setCopy("Copy unavailable");
          }
          setTimeout(() => setCopy(""), 2200);
        }}
      >
        {copy === "Copied" ? <Check size={15} /> : <Copy size={15} />}
        <span aria-live="polite">{copy || "Copy response"}</span>
      </Button>
    </>
  );
}

export function AssistantMessage({
  turn,
  retry,
  retryNow,
  waiting,
}: {
  turn: Turn;
  retry: () => void;
  retryNow?: () => void;
  waiting: boolean;
}) {
  return (
    <article className="assistant">
      <div className="mb-3 flex items-center gap-2 text-sm font-semibold">
        <Mark size={26} /> Knowvia AI
      </div>
      {turn.failed ? (
        <div role="alert">
          {turn.failed}{" "}
          <Button
            size="sm"
            variant="outline"
            onClick={retryNow ?? retry}
            disabled={!!retryNow && waiting}
          >
            <RotateCcw size={14} />
            {retryNow ? "Try again" : "Edit question"}
          </Button>
        </div>
      ) : turn.response ? (
        <Answer response={turn.response} />
      ) : (
        <p
          role="status"
          className="flex items-center gap-2 text-sm text-muted-foreground"
        >
          <LoaderCircle className="motion-safe:animate-spin" size={16} />
          Searching your documents…
        </p>
      )}
    </article>
  );
}
