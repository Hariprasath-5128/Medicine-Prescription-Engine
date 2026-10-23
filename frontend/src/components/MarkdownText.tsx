"use client";

import { MarkdownTextPrimitive } from "@assistant-ui/react-markdown";
import remarkGfm from "remark-gfm";

/**
 * Assistant text rendered as Markdown.
 *
 * The thread used to render replies with `whitespace-pre-wrap`, so the numbered
 * citation list arrived as an undifferentiated wall of text - the one part of
 * the answer a reader most needs to scan. The backend now emits Markdown for
 * the evidence block and this renders it.
 *
 * Components are styled explicitly rather than with a typography plugin: the
 * project has no @tailwindcss/typography, and clinical text is better served by
 * tight, predictable spacing than by prose defaults tuned for articles.
 */
export function MarkdownText() {
  return (
    <MarkdownTextPrimitive
      remarkPlugins={[remarkGfm]}
      className="text-[14px] leading-relaxed text-[var(--text)]"
      components={{
        p: ({ ...props }) => <p className="mb-3 last:mb-0" {...props} />,
        strong: ({ ...props }) => (
          <strong className="font-semibold text-[var(--text)]" {...props} />
        ),
        em: ({ ...props }) => <em className="italic" {...props} />,
        ul: ({ ...props }) => (
          <ul className="mb-3 list-disc space-y-1 pl-5 last:mb-0" {...props} />
        ),
        ol: ({ ...props }) => (
          <ol className="mb-3 list-decimal space-y-1.5 pl-5 last:mb-0" {...props} />
        ),
        li: ({ ...props }) => <li className="pl-1 marker:text-[var(--text-subtle)]" {...props} />,
        h1: ({ ...props }) => (
          <h3 className="mb-2 mt-4 text-[15px] font-semibold first:mt-0" {...props} />
        ),
        h2: ({ ...props }) => (
          <h3 className="mb-2 mt-4 text-[14px] font-semibold first:mt-0" {...props} />
        ),
        h3: ({ ...props }) => (
          <h4
            className="mb-1.5 mt-4 text-[11px] font-bold uppercase tracking-wider text-[var(--text-subtle)] first:mt-0"
            {...props}
          />
        ),
        a: ({ ...props }) => (
          // Citations point at nlm.nih.gov; open them away from the thread so a
          // half-read answer is not lost.
          <a
            target="_blank"
            rel="noopener noreferrer"
            className="break-words text-[var(--accent-hover)] underline decoration-[var(--accent-border)] underline-offset-2 hover:decoration-[var(--accent)]"
            {...props}
          />
        ),
        blockquote: ({ ...props }) => (
          <blockquote
            className="my-2 border-l-2 border-[var(--border-strong)] pl-3 text-[13px] italic text-[var(--text-muted)]"
            {...props}
          />
        ),
        hr: ({ ...props }) => (
          <hr className="my-4 border-[var(--border)]" {...props} />
        ),
        code: ({ ...props }) => (
          <code
            className="rounded bg-[var(--surface-muted)] px-1 py-0.5 text-[13px]"
            {...props}
          />
        ),
      }}
    />
  );
}
