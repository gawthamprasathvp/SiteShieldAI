import React from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  Brain,
  Camera,
  CheckCircle2,
  Cpu,
  HardHat,
  Layers,
  ShieldAlert,
  ShieldCheck,
  Video,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export default function LandingPage() {
  const { user } = useAuth();

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100">
      {/* Top Navbar */}
      <header className="border-b border-slate-800/80 bg-navy-900/70 backdrop-blur sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-safety-orange/15 border border-safety-orange/40 flex items-center justify-center text-safety-orange">
              <HardHat className="w-5 h-5" />
            </div>
            <span className="font-bold text-lg tracking-tight text-white">SiteShield AI</span>
          </div>
          <div className="flex items-center gap-4">
            <a href="#features" className="hidden sm:inline text-sm text-slate-300 hover:text-white transition-colors">
              Features
            </a>
            <a href="#architecture" className="hidden sm:inline text-sm text-slate-300 hover:text-white transition-colors">
              How It Works
            </a>
            <a href="#stack" className="hidden sm:inline text-sm text-slate-300 hover:text-white transition-colors">
              Technology
            </a>
            <Link to={user ? '/dashboard' : '/login'} className="btn-primary">
              {user ? 'Open Console' : 'Sign In'}
              <ArrowRight className="w-4 h-4" />
            </Link>
          </div>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative overflow-hidden border-b border-slate-800/70">
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top_right,_rgba(249,115,22,0.14),_transparent_55%)] pointer-events-none" />
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-20 lg:py-28 relative">
          <div className="max-w-3xl">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-safety-orange/10 border border-safety-orange/30 text-safety-orange text-xs font-semibold uppercase tracking-wider mb-6">
              <ShieldCheck className="w-3.5 h-3.5" />
              Industrial Computer Vision Safety Platform
            </div>
            <h1 className="text-4xl sm:text-5xl lg:text-6xl font-extrabold tracking-tight text-white leading-[1.1]">
              Intelligent Construction Safety Monitoring.
            </h1>
            <p className="mt-6 text-lg sm:text-xl text-slate-300 leading-relaxed max-w-2xl">
              Detect visible PPE violations, analyze site activity, and improve construction-site safety through AI.
            </p>
            <div className="mt-9 flex flex-wrap items-center gap-4">
              <Link to={user ? '/dashboard' : '/login'} className="btn-primary px-6 py-3 text-base">
                Launch Safety Console
                <ArrowRight className="w-4 h-4" />
              </Link>
              <Link to={user ? '/inspect/image' : '/login'} className="btn-secondary px-6 py-3 text-base">
                <Camera className="w-4 h-4 text-safety-orange" />
                Inspect Media
              </Link>
            </div>
            <p className="mt-6 text-xs text-slate-400">
              Safety-assistance platform designed to support — never replace — certified site safety inspectors and OSHA/ISO protocols.
            </p>
          </div>
        </div>
      </section>

      {/* Product Overview & Key Features */}
      <section id="features" className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-20">
        <div className="max-w-2xl mb-12">
          <h2 className="text-2xl sm:text-3xl font-bold text-white">End-to-End Site Safety Intelligence</h2>
          <p className="mt-3 text-slate-400">
            Built around three complementary deep-learning engines to maximize precision while suppressing false alarms from partial occlusion and transient frame flicker.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {[
            {
              icon: HardHat,
              title: '12-Class PPE & Equipment Detection',
              desc: 'Identifies workers, helmets, safety vests, gloves, boots, goggles, missing-PPE classes, and forklifts using fine-tuned YOLO26 CNN detection.',
            },
            {
              icon: CheckCircle2,
              title: 'Worker-Level Spatial Association',
              desc: 'Maps helmets to head regions, vests to torsos, and boots to foot regions with frame-boundary visibility checks to prevent false violations.',
            },
            {
              icon: Video,
              title: 'ByteTrack + LSTM Temporal Analysis',
              desc: 'Tracks workers across video frames, aggregates multi-frame sequences, and suppresses single-frame jitter before confirming persistent incidents.',
            },
            {
              icon: Activity,
              title: 'Autoencoder Scene Anomaly Scan',
              desc: 'Evaluates reconstruction error against validation-calibrated thresholds and renders pixel-level anomaly heatmaps as an independent inspection signal.',
            },
            {
              icon: ShieldAlert,
              title: 'Configurable Severity Rules Engine',
              desc: 'Customize required PPE policies, forklift proximity escalation, confidence thresholds, and persistence windows per construction site.',
            },
            {
              icon: Layers,
              title: 'Audit-Ready Incident Review',
              desc: 'Stores full evidence crops, timestamps, visibility indicators, and reviewer comments with one-click CSV reporting.',
            },
          ].map(({ icon: Icon, title, desc }) => (
            <div key={title} className="industrial-card p-6 hover:border-safety-orange/40 transition-colors">
              <div className="w-10 h-10 rounded-lg bg-safety-orange/15 border border-safety-orange/30 flex items-center justify-center text-safety-orange mb-4">
                <Icon className="w-5 h-5" />
              </div>
              <h3 className="text-base font-semibold text-white">{title}</h3>
              <p className="mt-2 text-sm text-slate-400 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* How It Works */}
      <section id="architecture" className="border-y border-slate-800/80 bg-navy-900/40 py-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <h2 className="text-2xl sm:text-3xl font-bold text-white mb-10">How SiteShield AI Works</h2>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
            {[
              {
                step: '01',
                title: 'CNN Feature Extraction',
                text: 'Fine-tuned YOLO26 extracts spatial features and localizes workers, PPE items, visible missing-PPE indicators, and forklifts.',
              },
              {
                step: '02',
                title: 'Anatomical PPE Pairing',
                text: 'Each PPE detection is exclusively paired with the owning worker body region; clipped or occluded zones trigger manual review.',
              },
              {
                step: '03',
                title: 'Autoencoder Scene Check',
                text: 'A Convolutional Autoencoder measures reconstruction error on the scene independently to flag unusual objects or hazards.',
              },
              {
                step: '04',
                title: 'ByteTrack & LSTM Confirmation',
                text: 'Worker IDs are tracked across sampled video frames and scored via LSTM + persistence rules to emit deduplicated incidents.',
              },
            ].map((item) => (
              <div key={item.step} className="industrial-card p-6 relative">
                <div className="font-mono text-xs font-bold text-safety-orange mb-2">STAGE {item.step}</div>
                <h3 className="font-semibold text-white text-base">{item.title}</h3>
                <p className="mt-2 text-sm text-slate-400 leading-relaxed">{item.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Technology Stack */}
      <section id="stack" className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-20">
        <div className="industrial-card p-8 flex flex-col lg:flex-row lg:items-center justify-between gap-8">
          <div>
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-safety-orange mb-2">
              <Cpu className="w-4 h-4" />
              Production Stack
            </div>
            <h2 className="text-2xl font-bold text-white">Engineered for CPU &amp; GPU Deployments</h2>
            <p className="mt-2 text-sm text-slate-400 max-w-xl">
              Powered by PyTorch, Ultralytics YOLO26, OpenCV, ByteTrack, FastAPI, SQLAlchemy, and React + Tailwind CSS.
            </p>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono">
            {[
              'Ultralytics YOLO26',
              'PyTorch Autoencoder',
              'PyTorch LSTM',
              'ByteTrack + OpenCV',
              'FastAPI + SQLAlchemy',
              'React + Recharts',
            ].map((tech) => (
              <div
                key={tech}
                className="px-3.5 py-2.5 rounded-lg bg-navy-950 border border-slate-800 text-slate-200 flex items-center gap-2"
              >
                <Brain className="w-3.5 h-3.5 text-safety-orange shrink-0" />
                <span>{tech}</span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <footer className="border-t border-slate-800/80 py-8 text-center text-xs text-slate-500">
        SiteShield AI — Construction Safety Monitoring Platform • Safety-assistance decision support system
      </footer>
    </div>
  );
}
