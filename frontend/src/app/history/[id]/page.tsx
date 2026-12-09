import { Suspense } from "react";
import CallDetail from "./CallDetail";

export default function CallDetailPage() {
  return (
    <Suspense fallback={<main><p className="hint">Loading…</p></main>}>
      <CallDetail />
    </Suspense>
  );
}
