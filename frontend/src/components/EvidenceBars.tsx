import type { Hop } from "@/lib/callState";

export default function EvidenceBars({ hop }: { hop: Hop | null }) {
  const rows: [string, number | null, string][] = [
    ["Synthetic voice", hop?.q ?? null, "Smoothed detector probability q"],
    ["Speaker mismatch", hop?.r_spk ?? null, hop?.S != null ? `Similarity to enrolled voice ${hop.S.toFixed(2)}` : "No enrolled caller selected"],
    ["Prosody anomaly", hop?.r_pro ?? null, "Pitch, energy and rhythm vs. genuine speech"],
    ["Call context", hop?.r_ctx ?? null, "Caller, request and urgency"],
  ];
  return (
    <div className="evidence">
      {rows.map(([name, v, hint]) => (
        <div key={name} className="ev-row" title={hint}>
          <span className="ev-name">{name}</span>
          <span className="ev-track"><span className="ev-fill" style={{ width: `${v === null ? 0 : Math.round(100 * v)}%` }} /></span>
          <span className="ev-val">{v === null ? "–" : Math.round(100 * v)}</span>
        </div>
      ))}
    </div>
  );
}
