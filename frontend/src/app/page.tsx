"use client";

import {
  AssistantRuntimeProvider,
  useLocalRuntime,
  type ExportedMessageRepository,
} from "@assistant-ui/react";
import * as React from "react";
import { Thread } from "@/components/Thread";
import { prescriptionAdapter } from "@/lib/runtime";

/**
 * LocalRuntime holds the thread in memory only, so a refresh used to wipe the
 * conversation - including answers that took 15 s of GPU time to produce.
 *
 * sessionStorage, not localStorage: these are patient descriptions. They should
 * survive a reload but not outlive the tab, which matches how the rest of the
 * app treats this data (see lib/store.ts).
 */
const THREAD_KEY = "mpe.thread.v1";

export default function ChatPage() {
  const runtime = useLocalRuntime(prescriptionAdapter);

  // Restore once, before the first paint we care about. Guarded because a
  // stored thread from an older message shape must not break the page - a
  // corrupt entry is dropped rather than retried on every load.
  React.useEffect(() => {
    let saved: string | null = null;
    try {
      saved = sessionStorage.getItem(THREAD_KEY);
    } catch {
      return; // private mode, or storage disabled
    }
    if (!saved) return;
    try {
      const repository = JSON.parse(saved) as ExportedMessageRepository;
      if (repository?.messages?.length) runtime.thread.import(repository);
    } catch {
      try {
        sessionStorage.removeItem(THREAD_KEY);
      } catch {
        /* nothing more to do */
      }
    }
    // Runtime identity is stable for the life of the page; restoring once is
    // the intent, so this deliberately does not re-run.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  React.useEffect(() => {
    const persist = () => {
      try {
        const repository = runtime.thread.export();
        // Do not clobber a stored thread with the empty one that exists for a
        // moment on first mount, before the restore above lands.
        if (!repository.messages.length) return;
        sessionStorage.setItem(THREAD_KEY, JSON.stringify(repository));
      } catch {
        /* quota, private mode - losing history is not worth an error */
      }
    };
    return runtime.thread.subscribe(persist);
  }, [runtime]);

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <div className="flex min-h-0 flex-1 flex-col">
        <Thread />
      </div>
    </AssistantRuntimeProvider>
  );
}
