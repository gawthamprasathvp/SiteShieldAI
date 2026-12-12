import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Clock,
  Download,
  Loader2,
  PlayCircle,
  Upload,
  Users,
  Video,
} from 'lucide-react';
import { inspectionApi } from '../services/api';

export default function VideoInspectionPage() {
  const [file, setFile] = useState(null);
  const [jobId, setJobId] = useState(null);
  const [statusInfo, setStatusInfo] = useState(null);
  const [results, setResults] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!jobId) return;
    if (statusInfo?.status === 'completed' || statusInfo?.status === 'failed') return;

    const timer = setInterval(async () => {
      try {
        const st = await inspectionApi.getVideoStatus(jobId);
        setStatusInfo(st);
        if (st.status === 'completed') {
          const res = await inspectionApi.getVideoResults(jobId);
          setResults(res);
          clearInterval(timer);
        } else if (st.status === 'failed') {
          setError(st.error_message || 'Video analysis failed.');
          clearInterval(timer);
        }
      } catch (err) {
        setError(err.response?.data?.detail || 'Error polling video status.');
        clearInterval(timer);
      }
    }, 1500);

    return () => clearInterval(timer);
  }, [jobId, statusInfo?.status]);

  const handleUpload = async () => {
    if (!file) return;
    setUploading(true);
    setError('');
    setResults(null);
    setStatusInfo(null);
    try {
      const resp = await inspectionApi.inspectVideo(file);
      setJobId(resp.id);
      setStatusInfo({ id: resp.id, status: resp.status, progress: resp.progress });
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed uploading video.');
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">Video Safety &amp; Temporal Analysis</h1>
        <p className="text-sm text-slate-400 mt-1">
          Upload MP4, AVI, or MOV footage for ByteTrack multi-frame worker tracking, LSTM persistence confirmation, and duplicate incident suppression.
        </p>
      </div>

      {/* Upload Box */}
      <div className="industrial-card p-6 space-y-4">
        <div className="flex flex-col md:flex-row items-center gap-4">
          <label className="flex-1 w-full border-2 border-dashed border-slate-700 hover:border-safety-orange/60 rounded-xl p-6 text-center cursor-pointer transition-colors bg-navy-950/60">
            <input
              type="file"
              accept=".mp4,.avi,.mov,video/mp4,video/x-msvideo,video/quicktime"
              onChange={(e) => {
                setFile(e.target.files?.[0] || null);
                setError('');
              }}
              className="hidden"
            />
            <Upload className="w-8 h-8 text-safety-orange mx-auto mb-2" />
            <div className="text-sm font-medium text-white">
              {file ? file.name : 'Click to select recorded construction video'}
            </div>
            <div className="text-xs text-slate-400 mt-1">Supported formats: MP4, AVI, MOV (max 250 MB)</div>
          </label>

          <button
            onClick={handleUpload}
            disabled={!file || uploading || (statusInfo && ['queued', 'processing'].includes(statusInfo.status))}
            className="btn-primary w-full md:w-56 py-3"
          >
            {uploading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Video className="w-4 h-4" />}
            {uploading ? 'Uploading...' : 'Start Video Analysis'}
          </button>
        </div>

        {statusInfo && (
          <div className="p-4 rounded-lg bg-navy-950 border border-slate-800 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">
                Job #{statusInfo.id} — Status: <span className="uppercase text-safety-orange">{statusInfo.status}</span>
              </span>
              <span className="font-mono text-slate-300">{statusInfo.progress ?? 0}%</span>
            </div>
            <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-safety-orange transition-all duration-300"
                style={{ width: `${Math.min(100, statusInfo.progress ?? 0)}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <div className="p-3 rounded-lg bg-red-500/10 border border-red-500/30 text-red-300 text-xs">
            {error}
          </div>
        )}
      </div>

      {/* Completed Video Results */}
      {results && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 industrial-card p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                  <PlayCircle className="w-4 h-4 text-safety-orange" />
                  Annotated Output Video
                </h2>
                <a
                  href={inspectionApi.annotatedVideoUrl(results.id)}
                  download={`siteshield_video_${results.id}.mp4`}
                  className="btn-secondary py-1.5 px-3 text-xs"
                >
                  <Download className="w-3.5 h-3.5" />
                  Download MP4
                </a>
              </div>

              <div className="rounded-lg overflow-hidden bg-black border border-slate-800">
                <video
                  controls
                  className="w-full max-h-[480px]"
                  src={inspectionApi.annotatedVideoUrl(results.id)}
                />
              </div>

              {results.summary?.video_metadata && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs text-slate-300 pt-1">
                  <div className="p-2.5 rounded bg-navy-950 border border-slate-800">
                    <div className="text-slate-500">Duration</div>
                    <div className="font-mono">{results.summary.video_metadata.duration_seconds}s</div>
                  </div>
                  <div className="p-2.5 rounded bg-navy-950 border border-slate-800">
                    <div className="text-slate-500">Sampled Frames</div>
                    <div className="font-mono">
                      {results.summary.video_metadata.sampled_frames} / {results.summary.video_metadata.frames_processed}
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-navy-950 border border-slate-800">
                    <div className="text-slate-500">Resolution</div>
                    <div className="font-mono">
                      {results.summary.video_metadata.width}×{results.summary.video_metadata.height}
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-navy-950 border border-slate-800">
                    <div className="text-slate-500">Processing Time</div>
                    <div className="font-mono">{(results.processing_time_ms / 1000).toFixed(2)}s</div>
                  </div>
                </div>
              )}
            </div>

            <div className="industrial-card p-5 space-y-4">
              <h3 className="text-sm font-semibold text-white">Temporal Summary</h3>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="p-3 rounded-lg bg-navy-950 border border-slate-800">
                  <div className="text-slate-400">Tracked Workers</div>
                  <div className="text-xl font-bold text-white mt-0.5">{results.total_workers}</div>
                </div>
                <div className="p-3 rounded-lg bg-navy-950 border border-slate-800">
                  <div className="text-slate-400">Compliance</div>
                  <div className="text-xl font-bold text-emerald-400 mt-0.5">{results.compliance_percentage}%</div>
                </div>
                <div className="p-3 rounded-lg bg-navy-950 border border-slate-800">
                  <div className="text-slate-400">Persistent Violations</div>
                  <div className="text-xl font-bold text-red-400 mt-0.5">{results.total_violations}</div>
                </div>
                <div className="p-3 rounded-lg bg-navy-950 border border-slate-800">
                  <div className="text-slate-400">Manual Reviews</div>
                  <div className="text-xl font-bold text-amber-400 mt-0.5">{results.pending_reviews}</div>
                </div>
              </div>

              <div className="pt-2 border-t border-slate-800">
                <h4 className="text-xs font-semibold text-slate-300 mb-2 flex items-center gap-1.5">
                  <Clock className="w-3.5 h-3.5 text-safety-orange" />
                  Timestamped Incident Markers ({results.incidents?.length || 0})
                </h4>
                <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
                  {results.incidents?.length === 0 ? (
                    <div className="text-xs text-slate-500">No persistent violations or reviews flagged.</div>
                  ) : (
                    results.incidents.map((inc) => (
                      <div
                        key={inc.id}
                        className="p-2.5 rounded-lg bg-navy-950 border border-slate-800 text-xs flex items-center justify-between gap-2"
                      >
                        <div>
                          <div className="font-medium text-white">
                            {inc.violation_type.replaceAll('_', ' ')} (Worker #{inc.worker_tracking_id ?? 'N/A'})
                          </div>
                          <div className="text-slate-400 text-[11px]">
                            t = {inc.timestamp}s • Frame {inc.frame_number} • {inc.temporal_source}
                          </div>
                        </div>
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] uppercase font-semibold ${
                            inc.severity === 'critical' || inc.severity === 'high'
                              ? 'bg-red-500/15 text-red-300'
                              : 'bg-amber-500/15 text-amber-300'
                          }`}
                        >
                          {inc.severity}
                        </span>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* Tracked Workers Table */}
          {results.workers?.length > 0 && (
            <div className="industrial-card p-5">
              <h3 className="text-sm font-semibold text-white mb-4 flex items-center gap-2">
                <Users className="w-4 h-4 text-safety-orange" />
                Tracked Workers Across Video ({results.workers.length})
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-4">Track ID</th>
                      <th className="py-2 pr-4">Time Window</th>
                      <th className="py-2 pr-4">Helmet</th>
                      <th className="py-2 pr-4">Vest</th>
                      <th className="py-2 pr-4">Visibility</th>
                      <th className="py-2 pr-4">Final Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {results.workers.map((w) => (
                      <tr key={w.id}>
                        <td className="py-2.5 pr-4 font-mono text-white">#{w.tracking_id}</td>
                        <td className="py-2.5 pr-4 font-mono text-slate-300">
                          {w.first_seen}s – {w.last_seen}s
                        </td>
                        <td className="py-2.5 pr-4 capitalize">{w.helmet_status}</td>
                        <td className="py-2.5 pr-4 capitalize">{w.vest_status}</td>
                        <td className="py-2.5 pr-4 text-slate-400 max-w-xs truncate">{w.visibility_status}</td>
                        <td className="py-2.5 pr-4">
                          <span
                            className={`px-2 py-0.5 rounded-full text-[11px] ${
                              w.compliance_status === 'compliant'
                                ? 'bg-emerald-500/15 text-emerald-300'
                                : w.compliance_status === 'violation'
                                ? 'bg-red-500/15 text-red-300'
                                : 'bg-amber-500/15 text-amber-300'
                            }`}
                          >
                            {w.compliance_status}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
