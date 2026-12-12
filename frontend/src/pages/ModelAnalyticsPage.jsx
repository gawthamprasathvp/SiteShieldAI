import React, { useEffect, useState } from 'react';
import { Activity, Brain, Cpu, Layers, Play, RefreshCw } from 'lucide-react';
import { modelApi } from '../services/api';
import { useAuth } from '../context/AuthContext';

export default function ModelAnalyticsPage() {
  const { user } = useAuth();
  const [status, setStatus] = useState(null);
  const [metrics, setMetrics] = useState([]);
  const [loading, setLoading] = useState(true);
  const [trainMsg, setTrainMsg] = useState('');

  const loadData = () => {
    setLoading(true);
    Promise.all([modelApi.status(), modelApi.metrics()])
      .then(([st, met]) => {
        setStatus(st);
        setMetrics(met);
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleTriggerTrain = async () => {
    try {
      const res = await modelApi.train({ model_variant: 'yolo26n.pt', epochs: 10, imgsz: 640 });
      setTrainMsg(res.message);
      loadData();
    } catch (err) {
      setTrainMsg(err.response?.data?.detail || 'Could not start training.');
    }
  };

  if (loading) {
    return <div className="py-12 text-center text-sm text-slate-400">Loading model analytics...</div>;
  }

  const cnnMetrics = metrics.filter((m) => m.model_role === 'cnn_detector');
  const aeMetrics = metrics.filter((m) => m.model_role === 'autoencoder_anomaly');
  const lstmMetrics = metrics.filter((m) => m.model_role === 'lstm_temporal');
  const evalSummary = status?.evaluation_summary;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Model Performance &amp; Architecture Analytics</h1>
          <p className="text-sm text-slate-400 mt-1">
            Verified evaluation scores measured on held-out test sets. No fabricated or extrapolated metrics.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button onClick={loadData} className="btn-secondary">
            <RefreshCw className="w-4 h-4" />
            Refresh
          </button>
          {(user?.role === 'admin' || user?.role === 'safety_officer') && (
            <button onClick={handleTriggerTrain} className="btn-primary">
              <Play className="w-4 h-4" />
              Retrain CNN
            </button>
          )}
        </div>
      </div>

      {trainMsg && (
        <div className="p-3 rounded-lg bg-safety-orange/15 border border-safety-orange/30 text-xs text-orange-200">
          {trainMsg}
        </div>
      )}

      {/* Active Engine Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="industrial-card p-5 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase text-safety-orange flex items-center gap-1.5">
              <Cpu className="w-4 h-4" /> CNN Object Detector
            </span>
            <StatusDot ok={status?.detector?.loaded} />
          </div>
          <div className="text-sm font-mono text-white">{status?.detector?.model_version}</div>
          <div className="text-xs text-slate-400">
            Device: {status?.detector?.device} • Fine-tuned: {status?.detector?.is_fine_tuned ? 'Yes' : 'Pretrained baseline'}
          </div>
        </div>

        <div className="industrial-card p-5 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase text-sky-400 flex items-center gap-1.5">
              <Activity className="w-4 h-4" /> Autoencoder Anomaly
            </span>
            <StatusDot ok={status?.autoencoder?.loaded} />
          </div>
          <div className="text-sm font-mono text-white">{status?.autoencoder?.model_version}</div>
          <div className="text-xs text-slate-400">
            Validation Threshold (MSE): {status?.autoencoder?.threshold}
          </div>
        </div>

        <div className="industrial-card p-5 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase text-emerald-400 flex items-center gap-1.5">
              <Brain className="w-4 h-4" /> LSTM Temporal Analysis
            </span>
            <StatusDot ok={status?.lstm?.loaded} />
          </div>
          <div className="text-sm font-mono text-white">{status?.lstm?.model_version}</div>
          <div className="text-xs text-slate-400">
            Seq Len: {status?.lstm?.seq_len} • Rule Persistence Engine: Active
          </div>
        </div>
      </div>

      {/* CNN Detector Comparison Table */}
      <MetricSection
        title="1. CNN PPE Object Detection Evaluation (Baseline vs Fine-Tuned)"
        rows={cnnMetrics}
        emptyMsg="No CNN evaluation metrics recorded yet. Run ml/evaluation/evaluate_cnn.py."
      />

      {/* Per-Class Evaluation Table */}
      {evalSummary?.per_class && (
        <div className="industrial-card p-5">
          <h3 className="text-sm font-semibold text-white mb-4 flex items-center gap-2">
            <Layers className="w-4 h-4 text-safety-orange" />
            Per-Class Held-Out Test Performance ({evalSummary.best_model_name})
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4">Class</th>
                  <th className="py-2 pr-4">Precision</th>
                  <th className="py-2 pr-4">Recall</th>
                  <th className="py-2 pr-4">mAP@50</th>
                  <th className="py-2 pr-4">mAP@50-95</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {evalSummary.per_class.map((c) => (
                  <tr key={c.class_name}>
                    <td className="py-2 pr-4 font-medium text-white">{c.class_name}</td>
                    <td className="py-2 pr-4 font-mono">{(c.precision * 100).toFixed(2)}%</td>
                    <td className="py-2 pr-4 font-mono">{(c.recall * 100).toFixed(2)}%</td>
                    <td className="py-2 pr-4 font-mono text-emerald-400">{(c.map50 * 100).toFixed(2)}%</td>
                    <td className="py-2 pr-4 font-mono text-slate-300">{(c.map50_95 * 100).toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Autoencoder & LSTM Separate Sections */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <MetricSection
          title="2. Convolutional Autoencoder Anomaly Evaluation"
          rows={aeMetrics}
          emptyMsg="Autoencoder evaluation not yet recorded."
        />
        <MetricSection
          title="3. LSTM Temporal Sequence Classifier Evaluation"
          rows={lstmMetrics}
          emptyMsg="LSTM evaluation not yet recorded."
        />
      </div>

      {/* Real Generated Evaluation Charts / Artifacts */}
      {status?.available_artifacts?.length > 0 && (
        <div className="industrial-card p-5 space-y-4">
          <h3 className="text-sm font-semibold text-white">Generated Training &amp; Evaluation Artifacts</h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {status.available_artifacts.map((fname) => (
              <div key={fname} className="rounded-lg bg-navy-950 border border-slate-800 p-3 space-y-2">
                <div className="text-xs font-mono text-slate-300">{fname}</div>
                <img
                  src={modelApi.artifactUrl(fname)}
                  alt={fname}
                  className="w-full rounded border border-slate-800/60 bg-white/5"
                />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function StatusDot({ ok }) {
  return (
    <span
      className={`px-2 py-0.5 rounded-full text-[11px] font-medium ${
        ok ? 'bg-emerald-500/15 text-emerald-300' : 'bg-amber-500/15 text-amber-300'
      }`}
    >
      {ok ? 'Loaded' : 'Fallback / Untrained'}
    </span>
  );
}

function MetricSection({ title, rows, emptyMsg }) {
  return (
    <div className="industrial-card p-5">
      <h3 className="text-sm font-semibold text-white mb-4">{title}</h3>
      {rows.length === 0 ? (
        <div className="text-xs text-slate-500 py-4">{emptyMsg}</div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400">
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">Version</th>
                <th className="py-2 pr-4">Precision</th>
                <th className="py-2 pr-4">Recall</th>
                <th className="py-2 pr-4">F1</th>
                <th className="py-2 pr-4">mAP@50</th>
                <th className="py-2 pr-4">mAP@50-95</th>
                <th className="py-2 pr-4">Latency</th>
                <th className="py-2 pr-4">Dataset</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {rows.map((m) => (
                <tr key={m.id}>
                  <td className="py-2.5 pr-4 font-semibold text-white">{m.model_name}</td>
                  <td className="py-2.5 pr-4 font-mono text-slate-300">{m.model_version}</td>
                  <td className="py-2.5 pr-4 font-mono">{m.precision !== null ? `${(m.precision * 100).toFixed(2)}%` : '—'}</td>
                  <td className="py-2.5 pr-4 font-mono">{m.recall !== null ? `${(m.recall * 100).toFixed(2)}%` : '—'}</td>
                  <td className="py-2.5 pr-4 font-mono text-safety-orange">{m.f1_score !== null ? `${(m.f1_score * 100).toFixed(2)}%` : '—'}</td>
                  <td className="py-2.5 pr-4 font-mono text-emerald-400">{m.map50 !== null ? `${(m.map50 * 100).toFixed(2)}%` : '—'}</td>
                  <td className="py-2.5 pr-4 font-mono">{m.map50_95 !== null ? `${(m.map50_95 * 100).toFixed(2)}%` : '—'}</td>
                  <td className="py-2.5 pr-4 font-mono">{m.inference_latency_ms !== null ? `${m.inference_latency_ms.toFixed(1)} ms` : '—'}</td>
                  <td className="py-2.5 pr-4 text-slate-400">{m.evaluation_dataset}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
