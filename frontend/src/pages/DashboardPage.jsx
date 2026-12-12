import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ClipboardCheck,
  Eye,
  HardHat,
  ShieldAlert,
  Users,
  Video,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { dashboardApi } from '../services/api';

const SEVERITY_COLORS = {
  critical: '#EF4444',
  high: '#F97316',
  medium: '#F59E0B',
  review_required: '#38BDF8',
};

export default function DashboardPage() {
  const [summary, setSummary] = useState(null);
  const [trends, setTrends] = useState([]);
  const [violations, setViolations] = useState({ by_category: [], by_severity: [] });
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([dashboardApi.summary(), dashboardApi.trends(), dashboardApi.violations()])
      .then(([sumRes, trRes, violRes]) => {
        setSummary(sumRes);
        setTrends(trRes.compliance_trend || []);
        setViolations(violRes);
      })
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="space-y-6 animate-pulse">
        <div className="h-8 w-56 bg-navy-800 rounded" />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((k) => (
            <div key={k} className="h-28 bg-navy-900 rounded-xl border border-slate-800" />
          ))}
        </div>
      </div>
    );
  }

  const hasData = summary?.has_data;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Safety Operations Overview</h1>
          <p className="text-sm text-slate-400 mt-1">
            Live metrics aggregated directly from completed image and video inspections.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <Link to="/inspect/image" className="btn-secondary">
            <Camera className="w-4 h-4 text-safety-orange" />
            Inspect Image
          </Link>
          <Link to="/inspect/video" className="btn-primary">
            <Video className="w-4 h-4" />
            Inspect Video
          </Link>
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          title="Total Inspections"
          value={summary?.total_inspections ?? 0}
          icon={ClipboardCheck}
          accent="text-slate-200"
        />
        <KpiCard
          title="Workers Detected"
          value={summary?.total_workers_detected ?? 0}
          icon={Users}
          accent="text-sky-400"
        />
        <KpiCard
          title="PPE Compliance"
          value={
            summary?.compliance_percentage !== null && summary?.compliance_percentage !== undefined
              ? `${summary.compliance_percentage}%`
              : '—'
          }
          icon={CheckCircle2}
          accent="text-emerald-400"
        />
        <KpiCard
          title="Total Violations"
          value={summary?.total_violations ?? 0}
          icon={AlertTriangle}
          accent="text-red-400"
        />
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <KpiCard
          title="Critical Incidents"
          value={summary?.critical_incidents ?? 0}
          icon={ShieldAlert}
          accent="text-red-500"
        />
        <KpiCard
          title="Pending Manual Reviews"
          value={summary?.pending_manual_reviews ?? 0}
          icon={Eye}
          accent="text-amber-400"
        />
        <KpiCard
          title="Most Common Violation"
          value={summary?.most_common_violation ? summary.most_common_violation.replaceAll('_', ' ') : 'None recorded'}
          icon={HardHat}
          accent="text-safety-orange"
          smallValue
        />
      </div>

      {!hasData ? (
        <div className="industrial-card p-12 text-center">
          <HardHat className="w-12 h-12 text-safety-orange mx-auto mb-4 opacity-80" />
          <h2 className="text-lg font-semibold text-white">No Inspection Data Recorded Yet</h2>
          <p className="text-sm text-slate-400 max-w-md mx-auto mt-2">
            Upload a construction site image or recorded video to run CNN PPE detection, Autoencoder anomaly scanning, and LSTM temporal tracking.
          </p>
          <div className="mt-6 flex justify-center gap-3">
            <Link to="/inspect/image" className="btn-primary">
              <Camera className="w-4 h-4" />
              Run First Image Inspection
            </Link>
            <Link to="/inspect/video" className="btn-secondary">
              <Video className="w-4 h-4" />
              Upload Video
            </Link>
          </div>
        </div>
      ) : (
        <>
          {/* Charts Row 1 */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="industrial-card p-5">
              <h3 className="text-sm font-semibold text-white mb-4">Compliance Trend &amp; Daily Incidents</h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={trends}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="date" stroke="#94A3B8" fontSize={11} />
                    <YAxis yAxisId="left" stroke="#10B981" fontSize={11} domain={[0, 100]} />
                    <YAxis yAxisId="right" orientation="right" stroke="#F97316" fontSize={11} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0B1120', borderColor: '#334155', fontSize: 12 }}
                    />
                    <Line
                      yAxisId="left"
                      type="monotone"
                      dataKey="compliance_percentage"
                      name="Compliance %"
                      stroke="#10B981"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                    />
                    <Line
                      yAxisId="right"
                      type="monotone"
                      dataKey="incident_count"
                      name="Incidents"
                      stroke="#F97316"
                      strokeWidth={2}
                      dot={{ r: 3 }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="industrial-card p-5">
              <h3 className="text-sm font-semibold text-white mb-4">Violations by Category</h3>
              <div className="h-64">
                {violations.by_category.length === 0 ? (
                  <div className="h-full flex items-center justify-center text-sm text-slate-500">
                    No active violations recorded.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={violations.by_category}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                      <XAxis dataKey="category" stroke="#94A3B8" fontSize={11} />
                      <YAxis stroke="#94A3B8" fontSize={11} allowDecimals={false} />
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0B1120', borderColor: '#334155', fontSize: 12 }}
                      />
                      <Bar dataKey="count" name="Count" fill="#F97316" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          </div>

          {/* Charts Row 2: Severity + Model Metrics */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="industrial-card p-5">
              <h3 className="text-sm font-semibold text-white mb-4">Incident Severity Distribution</h3>
              <div className="h-64">
                {violations.by_severity.length === 0 ? (
                  <div className="h-full flex items-center justify-center text-sm text-slate-500">
                    No severity records available.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={violations.by_severity}
                        dataKey="count"
                        nameKey="severity"
                        cx="50%"
                        cy="50%"
                        innerRadius={52}
                        outerRadius={84}
                        paddingAngle={3}
                        label={({ severity, count }) => `${severity}: ${count}`}
                      >
                        {violations.by_severity.map((entry) => (
                          <Cell
                            key={entry.severity}
                            fill={SEVERITY_COLORS[entry.severity] || '#64748B'}
                          />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{ backgroundColor: '#0B1120', borderColor: '#334155', fontSize: 12 }}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>

            <div className="industrial-card p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-sm font-semibold text-white">Model Evaluation Summary</h3>
                <Link to="/analytics" className="text-xs text-safety-orange hover:underline">
                  Full Analytics
                </Link>
              </div>
              {summary.model_metrics?.length > 0 ? (
                <div className="space-y-3">
                  {summary.model_metrics.slice(0, 4).map((m, idx) => (
                    <div
                      key={`${m.model_name}-${idx}`}
                      className="p-3 rounded-lg bg-navy-950/80 border border-slate-800 flex items-center justify-between text-xs"
                    >
                      <div>
                        <div className="font-semibold text-white">{m.model_name}</div>
                        <div className="text-slate-400">
                          {m.model_role} • {m.model_version}
                        </div>
                      </div>
                      <div className="flex items-center gap-4 font-mono">
                        {m.map50 !== null && (
                          <div>
                            <span className="text-slate-500">mAP50:</span>{' '}
                            <span className="text-emerald-400">{(m.map50 * 100).toFixed(1)}%</span>
                          </div>
                        )}
                        {m.f1_score !== null && (
                          <div>
                            <span className="text-slate-500">F1:</span>{' '}
                            <span className="text-safety-orange">{(m.f1_score * 100).toFixed(1)}%</span>
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="h-52 flex items-center justify-center text-sm text-slate-500">
                  No evaluation metrics stored yet. Run model evaluation to populate.
                </div>
              )}
            </div>
          </div>

          {/* Recent Inspection Activity */}
          <div className="industrial-card p-5">
            <h3 className="text-sm font-semibold text-white mb-4">Recent Inspection Activity</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2.5 pr-4">ID</th>
                    <th className="py-2.5 pr-4">Type</th>
                    <th className="py-2.5 pr-4">Source File</th>
                    <th className="py-2.5 pr-4">Workers</th>
                    <th className="py-2.5 pr-4">Violations</th>
                    <th className="py-2.5 pr-4">Compliance</th>
                    <th className="py-2.5 pr-4">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {summary.recent_activity.map((row) => (
                    <tr key={row.id} className="hover:bg-navy-800/40">
                      <td className="py-2.5 pr-4 font-mono text-slate-300">#{row.id}</td>
                      <td className="py-2.5 pr-4 uppercase font-medium text-slate-300">{row.inspection_type}</td>
                      <td className="py-2.5 pr-4 text-slate-200 max-w-xs truncate">{row.source_filename}</td>
                      <td className="py-2.5 pr-4">{row.total_workers}</td>
                      <td className="py-2.5 pr-4 text-red-400 font-medium">{row.total_violations}</td>
                      <td className="py-2.5 pr-4 text-emerald-400 font-mono">{row.compliance_percentage}%</td>
                      <td className="py-2.5 pr-4">
                        <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                          {row.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function KpiCard({ title, value, icon: Icon, accent, smallValue = false }) {
  return (
    <div className="industrial-card p-5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-slate-400 uppercase tracking-wider">{title}</span>
        <Icon className={`w-4 h-4 ${accent}`} />
      </div>
      <div className={`mt-2 font-bold ${smallValue ? 'text-lg capitalize' : 'text-2xl'} text-white`}>
        {value}
      </div>
    </div>
  );
}
