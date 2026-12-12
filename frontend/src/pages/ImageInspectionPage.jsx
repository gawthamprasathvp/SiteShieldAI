import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Download,
  Eye,
  HelpCircle,
  Loader2,
  Upload,
} from 'lucide-react';
import { inspectionApi } from '../services/api';

export default function ImageInspectionPage() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [detections, setDetections] = useState([]);
  const [viewMode, setViewMode] = useState('annotated'); // annotated | heatmap

  const handleFileChange = (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setFile(f);
    setError('');
    setResult(null);
    setDetections([]);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError('');
    try {
      const res = await inspectionApi.inspectImage(file);
      setResult(res);
      setViewMode('annotated');
      const dets = await inspectionApi.getDetections(res.id);
      setDetections(dets);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to analyze image.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Image Safety Inspection</h1>
        <p className="text-sm text-slate-400 mt-1">
          Upload a JPG, JPEG, or PNG construction image to run CNN PPE detection, worker-level body region pairing, and Autoencoder anomaly analysis.
        </p>
      </div>

      {/* Upload Bar */}
      <div className="industrial-card p-6">
        <div className="flex flex-col md:flex-row items-center gap-4">
          <label className="flex-1 w-full border-2 border-dashed border-slate-700 hover:border-safety-orange/60 rounded-xl p-6 text-center cursor-pointer transition-colors bg-navy-950/60">
            <input
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              onChange={handleFileChange}
              className="hidden"
            />
            <Upload className="w-8 h-8 text-safety-orange mx-auto mb-2" />
            <div className="text-sm font-medium text-white">
              {file ? file.name : 'Click to select construction site image'}
            </div>
            <div className="text-xs text-slate-400 mt-1">Supported formats: JPG, JPEG, PNG (max 20 MB)</div>
          </label>

          <div className="flex flex-col gap-2 w-full md:w-56">
            <button
              onClick={handleAnalyze}
              disabled={!file || loading}
              className="btn-primary w-full py-3"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Camera className="w-4 h-4" />}
              {loading ? 'Analyzing...' : 'Run AI Analysis'}
            </button>
            {result && (
              <a
                href={inspectionApi.annotatedImageUrl(result.id)}
                download={`siteshield_inspection_${result.id}.jpg`}
                className="btn-secondary w-full py-2.5"
              >
                <Download className="w-4 h-4" />
                Download Annotated
              </a>
            )}
          </div>
        </div>

        {error && (
          <div className="mt-4 p-3 rounded-lg bg-red-500/10 border border-red-500/30 text-red-300 text-xs">
            {error}
          </div>
        )}
      </div>

      {/* Preview / Results View */}
      {(previewUrl || result) && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Visual Canvas */}
          <div className="lg:col-span-2 industrial-card p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white">
                {result ? `Inspection #${result.id} Output` : 'Selected Source Image'}
              </h2>
              {result && result.anomaly_heatmap_path && (
                <div className="flex rounded-lg bg-navy-950 p-1 border border-slate-800 text-xs">
                  <button
                    onClick={() => setViewMode('annotated')}
                    className={`px-3 py-1 rounded ${
                      viewMode === 'annotated' ? 'bg-safety-orange text-white' : 'text-slate-400'
                    }`}
                  >
                    PPE Annotations
                  </button>
                  <button
                    onClick={() => setViewMode('heatmap')}
                    className={`px-3 py-1 rounded ${
                      viewMode === 'heatmap' ? 'bg-safety-orange text-white' : 'text-slate-400'
                    }`}
                  >
                    Anomaly Heatmap
                  </button>
                </div>
              )}
            </div>

            <div className="rounded-lg overflow-hidden bg-navy-950 border border-slate-800 flex items-center justify-center max-h-[540px]">
              <img
                src={
                  result
                    ? viewMode === 'heatmap' && result.anomaly_heatmap_path
                      ? inspectionApi.anomalyHeatmapUrl(result.id)
                      : inspectionApi.annotatedImageUrl(result.id)
                    : previewUrl
                }
                alt="Construction site inspection"
                className="max-h-[540px] w-auto object-contain"
              />
            </div>

            {result && (
              <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400 pt-1">
                <span>Model: <span className="font-mono text-slate-200">{result.model_version}</span></span>
                <span>Inference Latency: <span className="font-mono text-slate-200">{result.processing_time_ms} ms</span></span>
              </div>
            )}
          </div>

          {/* Right Summary Panel */}
          <div className="space-y-4">
            {result && (
              <>
                <div className="industrial-card p-5 space-y-3">
                  <h3 className="text-sm font-semibold text-white">Inspection Summary</h3>
                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div className="p-3 rounded-lg bg-navy-950 border border-slate-800">
                      <div className="text-slate-400">Workers</div>
                      <div className="text-xl font-bold text-white mt-0.5">{result.total_workers}</div>
                    </div>
                    <div className="p-3 rounded-lg bg-navy-950 border border-slate-800">
                      <div className="text-slate-400">Compliance</div>
                      <div className="text-xl font-bold text-emerald-400 mt-0.5">{result.compliance_percentage}%</div>
                    </div>
                    <div className="p-3 rounded-lg bg-navy-950 border border-slate-800">
                      <div className="text-slate-400">Violations</div>
                      <div className="text-xl font-bold text-red-400 mt-0.5">{result.total_violations}</div>
                    </div>
                    <div className="p-3 rounded-lg bg-navy-950 border border-slate-800">
                      <div className="text-slate-400">Manual Reviews</div>
                      <div className="text-xl font-bold text-amber-400 mt-0.5">{result.pending_reviews}</div>
                    </div>
                  </div>
                </div>

                {/* Autoencoder Anomaly Signal */}
                <div className="industrial-card p-5 space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                      <Activity className="w-4 h-4 text-safety-orange" />
                      Autoencoder Scene Signal
                    </h3>
                    {result.anomaly_score !== null && (
                      <span
                        className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
                          result.anomaly_flag
                            ? 'bg-amber-500/15 text-amber-300 border border-amber-500/30'
                            : 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                        }`}
                      >
                        {result.anomaly_flag ? 'Unusual Scene' : 'Normal Pattern'}
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    {result.summary?.anomaly?.message ||
                      'Secondary visual anomaly check independent of PPE classification.'}
                  </p>
                  {result.anomaly_score !== null && (
                    <div className="text-xs font-mono text-slate-300 pt-1">
                      Reconstruction MSE: {result.anomaly_score} (Threshold: {result.summary?.anomaly?.threshold})
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* Worker-Level PPE Matrix */}
      {result && result.workers?.length > 0 && (
        <div className="industrial-card p-5">
          <h3 className="text-sm font-semibold text-white mb-4">Worker-Level PPE Association &amp; Visibility</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2.5 pr-4">Worker ID</th>
                  <th className="py-2.5 pr-4">Helmet</th>
                  <th className="py-2.5 pr-4">Vest</th>
                  <th className="py-2.5 pr-4">Gloves</th>
                  <th className="py-2.5 pr-4">Boots</th>
                  <th className="py-2.5 pr-4">Goggles</th>
                  <th className="py-2.5 pr-4">Visibility</th>
                  <th className="py-2.5 pr-4">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {result.workers.map((w) => (
                  <tr key={w.id}>
                    <td className="py-2.5 pr-4 font-mono text-white">#{w.tracking_id}</td>
                    <td className="py-2.5 pr-4"><PpeBadge status={w.helmet_status} /></td>
                    <td className="py-2.5 pr-4"><PpeBadge status={w.vest_status} /></td>
                    <td className="py-2.5 pr-4"><PpeBadge status={w.gloves_status} /></td>
                    <td className="py-2.5 pr-4"><PpeBadge status={w.boots_status} /></td>
                    <td className="py-2.5 pr-4"><PpeBadge status={w.goggles_status} /></td>
                    <td className="py-2.5 pr-4 text-slate-300 max-w-xs truncate" title={w.visibility_status}>
                      {w.visibility_status}
                    </td>
                    <td className="py-2.5 pr-4">
                      <ComplianceBadge status={w.compliance_status} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Raw Detections Table */}
      {detections.length > 0 && (
        <div className="industrial-card p-5">
          <h3 className="text-sm font-semibold text-white mb-4">CNN Object Detections ({detections.length})</h3>
          <div className="overflow-x-auto max-h-72 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4">Class</th>
                  <th className="py-2 pr-4">Confidence</th>
                  <th className="py-2 pr-4">Bounding Box (x1, y1, x2, y2)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {detections.map((d) => (
                  <tr key={d.id}>
                    <td className="py-2 pr-4 font-medium text-white">{d.class_name}</td>
                    <td className="py-2 pr-4 font-mono text-slate-300">{(d.confidence * 100).toFixed(1)}%</td>
                    <td className="py-2 pr-4 font-mono text-slate-400">
                      [{Math.round(d.x1)}, {Math.round(d.y1)}, {Math.round(d.x2)}, {Math.round(d.y2)}]
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

function PpeBadge({ status }) {
  if (status === 'present') {
    return (
      <span className="inline-flex items-center gap-1 text-emerald-400">
        <CheckCircle2 className="w-3.5 h-3.5" /> Present
      </span>
    );
  }
  if (status === 'missing') {
    return (
      <span className="inline-flex items-center gap-1 text-red-400 font-medium">
        <AlertTriangle className="w-3.5 h-3.5" /> Missing
      </span>
    );
  }
  if (status === 'not_required') {
    return <span className="text-slate-500">Optional</span>;
  }
  return (
    <span className="inline-flex items-center gap-1 text-amber-400">
      <HelpCircle className="w-3.5 h-3.5" /> Review
    </span>
  );
}

function ComplianceBadge({ status }) {
  if (status === 'compliant') {
    return (
      <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
        Compliant
      </span>
    );
  }
  if (status === 'violation') {
    return (
      <span className="px-2 py-0.5 rounded-full bg-red-500/15 text-red-300 border border-red-500/30">
        Violation
      </span>
    );
  }
  return (
    <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30 flex items-center gap-1 w-fit">
      <Eye className="w-3 h-3" /> Manual Review
    </span>
  );
}
