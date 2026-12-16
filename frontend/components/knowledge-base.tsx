import { useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  FileText,
  LoaderCircle,
  MessageSquare,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import {
  errorMessage,
  listDocuments,
  request,
  upload,
  type DocumentInfo,
} from "@/lib/api";
import { Button } from "./ui/button";

const PAGE = 8;

export function useDocuments() {
  const [page, setPage] = useState(0);
  const [version, setVersion] = useState(0);
  const [data, setData] = useState<{
    rows: DocumentInfo[];
    error?: string;
    page: number;
    version: number;
  }>();
  useEffect(() => {
    const controller = new AbortController();
    listDocuments(page * PAGE, PAGE + 1, controller.signal)
      .then((rows) => {
        if (controller.signal.aborted) return;
        if (!rows.length && page) setPage(page - 1);
        else setData({ rows, page, version });
      })
      .catch((error) => {
        if (!controller.signal.aborted)
          setData({ rows: [], error: errorMessage(error), page, version });
      });
    return () => controller.abort();
  }, [page, version]);
  return {
    page,
    setPage,
    reload: () => setVersion((v) => v + 1),
    loading: data?.page !== page || data.version !== version,
    error: data?.error,
    rows: data?.rows.slice(0, PAGE) ?? [],
    more: (data?.rows.length ?? 0) > PAGE,
  };
}

function size(bytes: number | null) {
  if (bytes === null) return "Unknown size";
  if (bytes < 1024) return bytes + " B";
  return bytes < 1048576
    ? (bytes / 1024).toFixed(1) + " KB"
    : (bytes / 1048576).toFixed(1) + " MB";
}

export function KnowledgeBase({
  docs,
  start,
  removed,
}: {
  docs: ReturnType<typeof useDocuments>;
  start: (doc: DocumentInfo) => void;
  removed: (id: number) => void;
}) {
  const picker = useRef<HTMLInputElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const pending = useRef<AbortController | null>(null);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [selected, setSelected] = useState<DocumentInfo>();
  const [deleting, setDeleting] = useState(false);
  useEffect(() => () => pending.current?.abort(), []);

  async function run(
    label: string,
    work: (signal: AbortSignal) => Promise<void>,
  ) {
    if (pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setBusy(label);
    setNotice("");
    setError("");
    try {
      await work(controller.signal);
    } catch (e) {
      if (!controller.signal.aborted) setError(errorMessage(e));
    } finally {
      pending.current = null;
      setBusy("");
    }
  }

  function add(files: FileList | null) {
    if (!files?.length || busy) return;
    const file = files[0];
    setNotice("");
    if (
      files.length !== 1 ||
      !/\.(pdf|txt)$/i.test(file.name) ||
      !file.size ||
      file.size > 5 * 1024 * 1024
    ) {
      setError("Choose one nonempty PDF or TXT file up to 5 MiB.");
      return;
    }
    void run("Uploading and indexing " + file.name, async (signal) => {
      await upload(file, signal);
      docs.setPage(0);
      docs.reload();
      setNotice(file.name + " is ready to search.");
    });
  }

  function inspect(doc: DocumentInfo, remove = false) {
    setDeleting(remove);
    setSelected(doc);
    dialog.current?.showModal();
    if (!remove)
      void run("Loading details", async (signal) => {
        setSelected(
          await request<DocumentInfo>("documents/" + doc.id, { signal }),
        );
      });
    else setError("");
  }

  function destroy(doc: DocumentInfo) {
    void run("Deleting document", async (signal) => {
      await request<void>("documents/" + doc.id, { method: "DELETE", signal });
      dialog.current?.close();
      removed(doc.id);
      docs.reload();
      setNotice(doc.filename + " deleted.");
    });
  }

  return (
    <section className="library">
      <div className="mx-auto max-w-4xl">
        <h1 className="text-3xl font-semibold tracking-tight">
          Your documents
        </h1>
        <p className="mt-2 mb-6 text-sm text-muted-foreground">
          Add files to search them together or ask about a single document.
        </p>
        <input
          ref={picker}
          type="file"
          hidden
          accept=".pdf,.txt"
          aria-label="Choose document"
          onChange={(e) => {
            add(e.target.files);
            e.target.value = "";
          }}
        />
        <button
          className="dropzone"
          data-drag={drag}
          disabled={!!busy}
          onClick={() => picker.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            add(e.dataTransfer.files);
          }}
        >
          <UploadCloud size={28} />
          <span className="font-medium">
            Drop a file here or <u>browse files</u>
          </span>
          <small>PDF or UTF-8 TXT · Up to 5 MiB per file</small>
        </button>
        <p className="my-4 text-sm text-muted-foreground">
          Knowvia uses AI, can make mistakes
        </p>
        {busy && (
          <p
            role="status"
            className="flex items-center gap-2 break-all text-sm"
          >
            <LoaderCircle size={16} className="animate-spin" />
            {busy}
          </p>
        )}
        {notice && (
          <p role="status" className="break-all text-sm font-medium">
            {notice}
          </p>
        )}
        {error && (
          <p className="notice" role="alert">
            {error}
          </p>
        )}
        <div className="mt-6 flex items-center justify-between">
          <h2 className="font-semibold">Indexed files</h2>
          <Button
            variant="ghost"
            size="sm"
            disabled={docs.loading || !!busy}
            onClick={docs.reload}
          >
            Refresh
          </Button>
        </div>
        <div className="mt-2 rounded-xl border bg-card">
          {docs.loading ? (
            <p className="p-6" role="status">
              Loading documents…
            </p>
          ) : docs.error ? (
            <p className="p-6" role="alert">
              {docs.error}
            </p>
          ) : !docs.rows.length ? (
            <p className="p-8 text-center text-sm text-muted-foreground">
              No documents yet. Upload your first file above.
            </p>
          ) : (
            docs.rows.map((doc) => (
              <div className="file-row" key={doc.id}>
                <FileText
                  size={20}
                  className="shrink-0 text-muted-foreground"
                />
                <button
                  disabled={!!busy}
                  onClick={() => inspect(doc)}
                  className="min-w-0 flex-1 text-left"
                >
                  <span className="block truncate text-sm font-medium hover:underline">
                    {doc.filename}
                  </span>
                  <span className="text-xs text-muted-foreground">
                    {doc.file_type?.toUpperCase()} · {size(doc.file_size)} ·
                    Indexed {new Date(doc.indexed_at).toLocaleDateString()}
                  </span>
                </button>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={!!busy}
                  aria-label={"Ask about " + doc.filename}
                  onClick={() => start(doc)}
                >
                  <MessageSquare size={15} />
                  Ask
                </Button>
                <Button
                  size="icon"
                  disabled={!!busy}
                  variant="ghost"
                  aria-label={"Delete " + doc.filename}
                  onClick={() => inspect(doc, true)}
                >
                  <Trash2 size={17} />
                </Button>
              </div>
            ))
          )}
        </div>
        {(docs.page > 0 || docs.more) && (
          <div className="mt-4 flex items-center justify-end gap-3 text-sm">
            <Button
              variant="outline"
              size="icon"
              aria-label="Previous page"
              disabled={!docs.page || docs.loading || !!busy}
              onClick={() => docs.setPage(docs.page - 1)}
            >
              <ChevronLeft size={16} />
            </Button>
            Page {docs.page + 1}
            <Button
              variant="outline"
              size="icon"
              aria-label="Next page"
              disabled={!docs.more || docs.loading || !!busy}
              onClick={() => docs.setPage(docs.page + 1)}
            >
              <ChevronRight size={16} />
            </Button>
          </div>
        )}
        <dialog
          ref={dialog}
          className="info"
          aria-labelledby="file-title"
          onCancel={(e) => {
            if (busy && deleting) e.preventDefault();
          }}
        >
          <div className="flex items-center justify-between">
            <h2 id="file-title" className="font-semibold">
              {deleting ? "Delete document?" : "Document details"}
            </h2>
            <Button
              variant="ghost"
              size="icon"
              aria-label="Close"
              disabled={!!busy && deleting}
              onClick={() => dialog.current?.close()}
            >
              <X size={17} />
            </Button>
          </div>
          {selected && (
            <>
              <p className="my-3 break-all font-medium">{selected.filename}</p>
              {error && (
                <p role="alert" className="notice">
                  {error}
                </p>
              )}
              {deleting ? (
                <>
                  <p className="text-sm text-muted-foreground">
                    This permanently removes the file and indexed passages.
                    Existing chat answers stay in this tab.
                  </p>
                  <div className="mt-5 flex justify-end gap-2">
                    <Button
                      variant="outline"
                      disabled={!!busy}
                      onClick={() => dialog.current?.close()}
                    >
                      Cancel
                    </Button>
                    <Button disabled={!!busy} onClick={() => destroy(selected)}>
                      {busy ? "Deleting…" : "Delete document"}
                    </Button>
                  </div>
                </>
              ) : busy ? (
                <p role="status">{busy}</p>
              ) : (
                !error && (
                  <div className="space-y-3 text-sm">
                    <p>
                      {selected.file_type?.toUpperCase()} ·{" "}
                      {size(selected.file_size)}
                    </p>
                    <p>
                      Indexed {new Date(selected.indexed_at).toLocaleString()}
                    </p>
                    <p className="break-all text-xs text-muted-foreground">
                      SHA-256
                      <br />
                      {selected.content_hash ?? "Unavailable"}
                    </p>
                    <Button onClick={() => start(selected)}>
                      Ask about this file
                    </Button>
                  </div>
                )
              )}
            </>
          )}
        </dialog>
      </div>
    </section>
  );
}
