import React, { useEffect, useState } from 'react';
import { Download, Filter, MessageSquare, X } from 'lucide-react';
import { incidentsApi } from '../services/api';
import { useAuth } from '../context/AuthContext';

export default function IncidentsPage() {
  const { user } = useAuth();
  const [incidents, setIncidents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [filters, setFilters] = useState({
    violation_type: '',
    severity: '',
    review_status: '',
    date_from: '',
    date_to: '',
  });
  const [selected, setSelected] = useState(null);
  const [reviewStatus, setReviewStatus] = useState('reviewed');
  const [comment, setComment] = useState('');
  const [saving, setSaving] = useState(false);

  const fetchIncidents = () => {
    setLoading(true);
    const params = {};
    Object.entries(filters).forEach(([k, v]) => {
      if (v) params[k] = v;
    });
    incidentsApi
      .list(params)
      .then(setIncidents)
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    fetchIncidents();
  }, [filters]);

  const handleExport = async () => {
    const params = {};
    Object.entries(filters).forEach(([k, v]) => {
      if (v) params[k] = v;
    });
    const blob = await incidentsApi.exportCsv(params);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'siteshield_incidents_report.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleSaveReview = async (e) => {
    e.preventDefault();
    if (!selected) return;
    setSaving(true);
    try {
      const updated = await incidentsApi.review(selected.id, {
        review_status: reviewStatus,
        reviewer_comment: comment,
      });
      setIncidents((prev) => prev.map((i) => (i.id === updated.id ? updated : i)));
      setSelected(null);
    } finally {
      setSaving(false);
    }
  };

  const canReview = user?.role === 'admin' || user?.role === 'safety_officer';

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Incident Management</h1>
          <p className="text-sm text-slate-400 mt-1">
            Review detected violations, verify manual-review flags, mark false positives, and export compliance reports.
          </p>
        </div>
        <button onClick={handleExport} className="btn-secondary">
          <Download className="w-4 h-4 text-safety-orange" />
          Export CSV Report
        </button>
      </div>

      {/* Filters */}
      <div className="industrial-card p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Violation Type</label>
          <select
            value={filters.violation_type}
            onChange={(e) => setFilters({ ...filters, violation_type: e.target.value })}
            className="industrial-input w-full"
          >
            <option value="">All Types</option>
            <option value="no_helmet">No Helmet</option>
            <option value="no_vest">No Vest</option>
            <option value="no_gloves">No Gloves</option>
            <option value="no_boots">No Boots</option>
            <option value="no_goggles">No Goggles</option>
            <option value="forklift_proximity_violation">Forklift Danger Zone</option>
            <option value="uncertain_helmet">Uncertain Helmet</option>
            <option value="uncertain_vest">Uncertain Vest</option>
            <option value="scene_anomaly">Scene Anomaly</option>
          </select>
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Severity</label>
          <select
            value={filters.severity}
            onChange={(e) => setFilters({ ...filters, severity: e.target.value })}
            className="industrial-input w-full"
          >
            <option value="">All Severities</option>
            <option value="critical">Critical</option>
            <option value="high">High</option>
            <option value="medium">Medium</option>
            <option value="review_required">Review Required</option>
          </select>
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">Review Status</label>
          <select
            value={filters.review_status}
            onChange={(e) => setFilters({ ...filters, review_status: e.target.value })}
            className="industrial-input w-full"
          >
            <option value="">All Statuses</option>
            <option value="pending_review">Pending Review</option>
            <option value="confirmed">Confirmed</option>
            <option value="reviewed">Reviewed</option>
            <option value="false_positive">False Positive</option>
          </select>
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">From Date</label>
          <input
            type="date"
            value={filters.date_from}
            onChange={(e) => setFilters({ ...filters, date_from: e.target.value })}
            className="industrial-input w-full"
          />
        </div>
        <div>
          <label className="block text-[11px] text-slate-400 mb-1">To Date</label>
          <input
            type="date"
            value={filters.date_to}
            onChange={(e) => setFilters({ ...filters, date_to: e.target.value })}
            className="industrial-input w-full"
          />
        </div>
      </div>

      {/* Table */}
      <div className="industrial-card p-5">
        {loading ? (
          <div className="py-12 text-center text-sm text-slate-400">Loading incidents...</div>
        ) : incidents.length === 0 ? (
          <div className="py-12 text-center text-sm text-slate-500 flex flex-col items-center gap-2">
            <Filter className="w-8 h-8 opacity-50" />
            No incidents match the selected filters.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2.5 pr-4">ID</th>
                  <th className="py-2.5 pr-4">Date &amp; Time</th>
                  <th className="py-2.5 pr-4">Violation</th>
                  <th className="py-2.5 pr-4">Severity</th>
                  <th className="py-2.5 pr-4">Confidence</th>
                  <th className="py-2.5 pr-4">Worker ID</th>
                  <th className="py-2.5 pr-4">Visibility</th>
                  <th className="py-2.5 pr-4">Review Status</th>
                  <th className="py-2.5 pr-4">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {incidents.map((inc) => (
                  <tr key={inc.id} className="hover:bg-navy-800/40">
                    <td className="py-3 pr-4 font-mono text-slate-300">#{inc.id}</td>
                    <td className="py-3 pr-4 text-slate-300 whitespace-nowrap">
                      {new Date(inc.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 pr-4 font-medium text-white capitalize">
                      {inc.violation_type.replaceAll('_', ' ')}
                    </td>
                    <td className="py-3 pr-4">
                      <SeverityPill severity={inc.severity} />
                    </td>
                    <td className="py-3 pr-4 font-mono text-slate-300">
                      {(inc.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 pr-4 font-mono text-slate-300">
                      {inc.worker_tracking_id ? `#${inc.worker_tracking_id}` : 'Scene'}
                    </td>
                    <td className="py-3 pr-4 text-slate-400">{inc.visibility_status}</td>
                    <td className="py-3 pr-4">
                      <span className="px-2 py-0.5 rounded-full bg-slate-800 text-slate-200 capitalize">
                        {inc.review_status.replaceAll('_', ' ')}
                      </span>
                    </td>
                    <td className="py-3 pr-4">
                      <button
                        onClick={() => {
                          setSelected(inc);
                          setReviewStatus(inc.review_status);
                          setComment(inc.reviewer_comment || '');
                        }}
                        className="text-safety-orange hover:underline inline-flex items-center gap-1"
                      >
                        <MessageSquare className="w-3.5 h-3.5" />
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Review Modal */}
      {selected && (
        <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4">
          <div className="industrial-card max-w-lg w-full p-6 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-bold text-white">
                Incident #{selected.id} — {selected.violation_type.replaceAll('_', ' ')}
              </h3>
              <button onClick={() => setSelected(null)} className="text-slate-400 hover:text-white">
                <X className="w-5 h-5" />
              </button>
            </div>

            {selected.evidence_path && (
              <div className="rounded-lg overflow-hidden bg-navy-950 border border-slate-800 flex justify-center max-h-60">
                <img
                  src={`/outputs/${selected.evidence_path}`}
                  alt="Incident evidence"
                  className="max-h-60 object-contain"
                />
              </div>
            )}

            <div className="text-xs text-slate-300 bg-navy-950 p-3 rounded-lg border border-slate-800 space-y-1">
              <div><span className="text-slate-500">Corrective Action:</span> {selected.corrective_action}</div>
              <div><span className="text-slate-500">Temporal Source:</span> {selected.temporal_source} (Frame {selected.frame_number}, t={selected.timestamp}s)</div>
            </div>

            <form onSubmit={handleSaveReview} className="space-y-3">
              <div>
                <label className="block text-xs text-slate-300 mb-1">Review Decision</label>
                <select
                  disabled={!canReview}
                  value={reviewStatus}
                  onChange={(e) => setReviewStatus(e.target.value)}
                  className="industrial-input w-full"
                >
                  <option value="pending_review">Pending Review</option>
                  <option value="confirmed">Confirmed Violation</option>
                  <option value="reviewed">Reviewed / Acknowledged</option>
                  <option value="false_positive">False Positive</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-300 mb-1">Reviewer Comment</label>
                <textarea
                  disabled={!canReview}
                  rows={3}
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                  placeholder="Document verification notes or corrective action taken..."
                  className="industrial-input w-full"
                />
              </div>
              {canReview && (
                <div className="flex justify-end gap-2 pt-2">
                  <button type="button" onClick={() => setSelected(null)} className="btn-secondary">
                    Cancel
                  </button>
                  <button type="submit" disabled={saving} className="btn-primary">
                    {saving ? 'Saving...' : 'Save Review'}
                  </button>
                </div>
              )}
            </form>
          </div>
        </div>
      )}
    </div>
  );
}

function SeverityPill({ severity }) {
  const styles = {
    critical: 'bg-red-500/20 text-red-300 border-red-500/40',
    high: 'bg-safety-orange/20 text-orange-300 border-safety-orange/40',
    medium: 'bg-amber-500/20 text-amber-300 border-amber-500/40',
    review_required: 'bg-sky-500/20 text-sky-300 border-sky-500/40',
  };
  return (
    <span className={`px-2 py-0.5 rounded-full border text-[11px] uppercase font-semibold ${styles[severity] || 'bg-slate-800 text-slate-300'}`}>
      {severity.replaceAll('_', ' ')}
    </span>
  );
}
