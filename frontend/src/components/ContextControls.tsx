import type { CallContext } from "@/lib/api";

export default function ContextControls({ value, onChange }: { value: CallContext; onChange: (c: CallContext) => void }) {
  return (
    <fieldset className="ctx">
      <legend>Call context</legend>
      <label><input type="checkbox" checked={value.known_caller} onChange={(e) => onChange({ ...value, known_caller: e.target.checked })} /> Caller number is known</label>
      <label>Request
        <select value={value.request} onChange={(e) => onChange({ ...value, request: e.target.value as CallContext["request"] })}>
          <option value="none">None</option><option value="info">Personal information</option>
          <option value="otp">OTP / password</option><option value="money">Money transfer</option>
        </select>
      </label>
      <label>Urgency
        <select value={value.urgency} onChange={(e) => onChange({ ...value, urgency: e.target.value as CallContext["urgency"] })}>
          <option value="low">Normal</option><option value="high">Urgent / pressure</option>
        </select>
      </label>
    </fieldset>
  );
}
