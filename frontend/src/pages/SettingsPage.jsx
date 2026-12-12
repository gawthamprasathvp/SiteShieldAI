import React, { useEffect, useState } from 'react';
import { CheckCircle2, Save } from 'lucide-react';
import { settingsApi } from '../services/api';
import { useAuth } from '../context/AuthContext';

export default function SettingsPage() {
  const { user } = useAuth();
  const [form, setForm] = useState(null);
  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState('');

  useEffect(() => {
    settingsApi.get().then(setForm);
  }, []);

  const handleSave = async (e) => {
    e.preventDefault();
    setSaving(true);
    setSavedMsg('');
    try {
      const updated = await settingsApi.update(form);
      setForm(updated);
      setSavedMsg('Configuration saved to database.');
    } finally {
      setSaving(false);
    }
  };

  if (!form) {
    return <div className="py-12 text-center text-sm text-slate-400">Loading settings...</div>;
  }

  const canEdit = user?.role === 'admin' || user?.role === 'safety_officer';

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h1 className="text-2xl font-bold text-white">Safety Policy &amp; Inference Settings</h1>
        <p className="text-sm text-slate-400 mt-1">
          Configure detection thresholds, temporal persistence rules, required PPE policies, and camera parameters.
        </p>
      </div>

      {savedMsg && (
        <div className="p-3 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 text-xs flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4" />
          {savedMsg}
        </div>
      )}

      <form onSubmit={handleSave} className="space-y-6">
        <div className="industrial-card p-6 grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="sm:col-span-2 text-sm font-semibold text-white">Site &amp; Camera Profile</div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Site Name</label>
            <input
              disabled={!canEdit}
              value={form.site_name}
              onChange={(e) => setForm({ ...form, site_name: e.target.value })}
              className="industrial-input w-full"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Camera Feed Label</label>
            <input
              disabled={!canEdit}
              value={form.camera_name}
              onChange={(e) => setForm({ ...form, camera_name: e.target.value })}
              className="industrial-input w-full"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Target Camera FPS</label>
            <input
              type="number"
              min={1}
              max={60}
              disabled={!canEdit}
              value={form.camera_fps_target}
              onChange={(e) => setForm({ ...form, camera_fps_target: Number(e.target.value) })}
              className="industrial-input w-full"
            />
          </div>
          <div className="flex items-center gap-2 pt-6">
            <input
              id="rz-toggle"
              type="checkbox"
              disabled={!canEdit}
              checked={form.restricted_zone_enabled}
              onChange={(e) => setForm({ ...form, restricted_zone_enabled: e.target.checked })}
              className="rounded border-slate-600 bg-navy-950 text-safety-orange"
            />
            <label htmlFor="rz-toggle" className="text-xs text-slate-200">
              Treat active inspection zone as Restricted Danger Zone (escalate clear PPE violations to Critical)
            </label>
          </div>
        </div>

        <div className="industrial-card p-6 grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="sm:col-span-2 text-sm font-semibold text-white">Model Inference &amp; Temporal Thresholds</div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">
              Detection Confidence Threshold ({form.confidence_threshold})
            </label>
            <input
              type="range"
              min="0.10"
              max="0.90"
              step="0.05"
              disabled={!canEdit}
              value={form.confidence_threshold}
              onChange={(e) => setForm({ ...form, confidence_threshold: Number(e.target.value) })}
              className="w-full accent-safety-orange"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">
              Violation Persistence Duration (seconds)
            </label>
            <input
              type="number"
              step="0.5"
              min="0.5"
              max="30"
              disabled={!canEdit}
              value={form.violation_persistence_seconds}
              onChange={(e) => setForm({ ...form, violation_persistence_seconds: Number(e.target.value) })}
              className="industrial-input w-full"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">
              Video Frame Sampling Rate (process every Nth frame)
            </label>
            <input
              type="number"
              min="1"
              max="30"
              disabled={!canEdit}
              value={form.frame_sampling_rate}
              onChange={(e) => setForm({ ...form, frame_sampling_rate: Number(e.target.value) })}
              className="industrial-input w-full"
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">
              Autoencoder Anomaly Threshold (MSE)
            </label>
            <input
              type="number"
              step="0.001"
              min="0.001"
              max="1.0"
              disabled={!canEdit}
              value={form.anomaly_threshold}
              onChange={(e) => setForm({ ...form, anomaly_threshold: Number(e.target.value) })}
              className="industrial-input w-full"
            />
          </div>
        </div>

        <div className="industrial-card p-6 space-y-4">
          <div className="text-sm font-semibold text-white">Mandatory PPE Requirements</div>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
            {Object.entries(form.required_ppe || {}).map(([item, enabled]) => (
              <label
                key={item}
                className="flex items-center gap-2 p-3 rounded-lg bg-navy-950 border border-slate-800 cursor-pointer text-xs capitalize"
              >
                <input
                  type="checkbox"
                  disabled={!canEdit}
                  checked={enabled}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      required_ppe: { ...form.required_ppe, [item]: e.target.checked },
                    })
                  }
                  className="accent-safety-orange"
                />
                <span>{item}</span>
              </label>
            ))}
          </div>
        </div>

        <div className="industrial-card p-6 space-y-4">
          <div className="text-sm font-semibold text-white">Configurable Severity Mapping</div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {Object.entries(form.severity_mapping || {}).map(([key, sev]) => (
              <div key={key} className="flex items-center justify-between p-3 rounded-lg bg-navy-950 border border-slate-800 text-xs">
                <span className="capitalize text-slate-200">{key.replaceAll('_', ' ')}</span>
                <select
                  disabled={!canEdit}
                  value={sev}
                  onChange={(e) =>
                    setForm({
                      ...form,
                      severity_mapping: { ...form.severity_mapping, [key]: e.target.value },
                    })
                  }
                  className="industrial-input py-1 px-2 text-xs"
                >
                  <option value="critical">Critical</option>
                  <option value="high">High</option>
                  <option value="medium">Medium</option>
                  <option value="review_required">Review Required</option>
                </select>
              </div>
            ))}
          </div>
        </div>

        {canEdit && (
          <div className="flex justify-end">
            <button type="submit" disabled={saving} className="btn-primary px-6 py-2.5">
              <Save className="w-4 h-4" />
              {saving ? 'Saving...' : 'Save Configuration'}
            </button>
          </div>
        )}
      </form>
    </div>
  );
}
