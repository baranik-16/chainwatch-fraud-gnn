import { useEffect, useRef, useState } from 'react';
import {
  forceCenter,
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from 'd3';
import type { NeighborsResponse } from '../../lib/api';
import { riskHeatOklch } from '../../lib/riskHeat';
import { useAppStore } from '../../store/useAppStore';

interface SimNode extends SimulationNodeDatum {
  txId: number;
  label: number;
  label_text: 'illicit' | 'licit' | 'unknown';
  risk_score: number;
  hop: number;
  degree: number;
  is_center: boolean;
}

interface SimLink extends SimulationLinkDatum<SimNode> {
  source: number | SimNode;
  target: number | SimNode;
}

export interface SubgraphCanvasProps {
  data: NeighborsResponse;
  height?: number;
  onSelectTx?: (txId: number) => void;
}

/**
 * Interactive HiDPI Canvas renderer powered by d3-force for 1-2 hop transaction ego-subgraphs.
 * Nodes are coloured continuously in OKLCH by predicted risk heat with ring markers for ground truth.
 */
export function SubgraphCanvas({ data, height = 320, onSelectTx }: SubgraphCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const nodesRef = useRef<SimNode[]>([]);
  const theme = useAppStore((s) => s.theme);
  const [hovered, setHovered] = useState<SimNode | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const width = Math.max(280, container.clientWidth);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const simNodes: SimNode[] = data.nodes.map((n) => ({
      ...n,
      x: width / 2 + (n.is_center ? 0 : (Math.random() - 0.5) * 110),
      y: height / 2 + (n.is_center ? 0 : (Math.random() - 0.5) * 110),
    }));
    nodesRef.current = simNodes;

    const simLinks: SimLink[] = data.edges.map((e) => ({
      source: e.source,
      target: e.target,
    }));

    const edgeColor =
      theme === 'dark' ? 'rgba(240, 236, 228, 0.22)' : 'rgba(40, 36, 32, 0.20)';
    const labelInk = theme === 'dark' ? '#F3F1EC' : '#1E1B18';
    const centerRing = theme === 'dark' ? '#FFFFFF' : '#111827';

    const draw = () => {
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      // Draw directed payment edges with subtle arrowheads
      ctx.strokeStyle = edgeColor;
      ctx.lineWidth = 1.25;
      for (const link of simLinks) {
        const s = link.source as SimNode;
        const t = link.target as SimNode;
        if (s.x === undefined || s.y === undefined || t.x === undefined || t.y === undefined) {
          continue;
        }
        const dx = t.x - s.x;
        const dy = t.y - s.y;
        const dist = Math.hypot(dx, dy) || 1;
        const rT = t.is_center ? 13 : 8;
        const ex = t.x - (dx / dist) * (rT + 2);
        const ey = t.y - (dy / dist) * (rT + 2);

        ctx.beginPath();
        ctx.moveTo(s.x, s.y);
        ctx.lineTo(ex, ey);
        ctx.stroke();

        // Small directional chevron
        const angle = Math.atan2(dy, dx);
        const head = 5.5;
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - head * Math.cos(angle - 0.45), ey - head * Math.sin(angle - 0.45));
        ctx.lineTo(ex - head * Math.cos(angle + 0.45), ey - head * Math.sin(angle + 0.45));
        ctx.closePath();
        ctx.fillStyle = edgeColor;
        ctx.fill();
      }

      // Draw nodes with OKLCH risk heat
      for (const node of simNodes) {
        if (node.x === undefined || node.y === undefined) continue;
        const r = node.is_center ? 11.5 : node.hop === 1 ? 7.5 : 5.5;
        ctx.beginPath();
        ctx.arc(node.x, node.y, r, 0, Math.PI * 2);
        ctx.fillStyle = riskHeatOklch(node.risk_score, theme);
        ctx.fill();

        ctx.lineWidth = node.is_center ? 2.6 : node.label === 1 ? 1.8 : 1.1;
        ctx.strokeStyle = node.is_center
          ? centerRing
          : node.label === 1
            ? '#DC2626'
            : node.label === 0
              ? '#0D9488'
              : 'rgba(148,163,184,0.6)';
        ctx.stroke();

        if (node.is_center) {
          ctx.font = '600 11px Inter, system-ui, sans-serif';
          ctx.fillStyle = labelInk;
          ctx.textAlign = 'center';
          ctx.fillText(`#${node.txId}`, node.x, node.y - 16);
        }
      }

      ctx.restore();
    };

    const sim = forceSimulation<SimNode>(simNodes)
      .force(
        'link',
        forceLink<SimNode, SimLink>(simLinks)
          .id((d) => d.txId)
          .distance(48),
      )
      .force('charge', forceManyBody().strength(-135))
      .force('center', forceCenter(width / 2, height / 2))
      .force('collide', forceCollide<SimNode>((d) => (d.is_center ? 18 : 11)))
      .alphaDecay(0.04)
      .on('tick', () => {
        for (const n of simNodes) {
          n.x = Math.max(22, Math.min(width - 22, n.x ?? width / 2));
          n.y = Math.max(26, Math.min(height - 20, n.y ?? height / 2));
        }
        draw();
      });

    return () => {
      sim.stop();
    };
  }, [data, height, theme]);

  const findNearest = (clientX: number, clientY: number): SimNode | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    let best: SimNode | null = null;
    let bestD = 18;
    for (const n of nodesRef.current) {
      const d = Math.hypot((n.x ?? 0) - x, (n.y ?? 0) - y);
      if (d < bestD) {
        bestD = d;
        best = n;
      }
    }
    return best;
  };

  return (
    <div
      ref={containerRef}
      className="relative overflow-hidden rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-canvas)]"
    >
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={`Force-directed ${data.hops}-hop neighbourhood graph around transaction ${data.center_txId} with ${data.n_nodes} nodes and ${data.n_edges} edges`}
        onMouseMove={(e) => setHovered(findNearest(e.clientX, e.clientY))}
        onMouseLeave={() => setHovered(null)}
        onClick={(e) => {
          const hit = findNearest(e.clientX, e.clientY);
          if (hit && !hit.is_center && onSelectTx) {
            onSelectTx(hit.txId);
          }
        }}
        className="block w-full cursor-pointer"
      />

      {/* Legend strip */}
      <div className="pointer-events-none absolute top-2.5 left-3 flex flex-wrap items-center gap-2 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-surface)]/85 px-2.5 py-1 text-[11px] text-[var(--ink-secondary)] backdrop-blur-sm">
        <span className="tabular-nums font-medium text-[var(--ink-primary)]">
          {data.n_nodes} nodes · {data.n_edges} edges
        </span>
        <span>·</span>
        <span>Fill = OKLCH risk heat</span>
        {data.truncated && <span className="text-[var(--heat-warm)]">· capped</span>}
      </div>

      {/* Interactive hover tooltip */}
      {hovered && (
        <div className="surface-elevated pointer-events-none absolute right-3 bottom-3 rounded-xl px-3 py-2 text-xs tabular-nums">
          <div className="font-semibold text-[var(--ink-primary)]">
            tx #{hovered.txId} {hovered.is_center ? '(Center)' : `(Hop ${hovered.hop})`}
          </div>
          <div className="text-[var(--ink-secondary)]">
            Risk {(hovered.risk_score * 100).toFixed(1)}% · Label: {hovered.label_text} · deg{' '}
            {hovered.degree}
          </div>
          {!hovered.is_center && (
            <div className="mt-0.5 text-[10px] text-[var(--heat-cool)]">Click node to inspect</div>
          )}
        </div>
      )}
    </div>
  );
}
