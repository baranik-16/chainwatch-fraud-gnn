/**
 * Continuous "Risk as Heat" OKLCH color mapping.
 * Maps probability in [0, 1] smoothly from cool teal-blue (low risk) through
 * warm amber-gold (elevated) to coral-red (critical illicit risk).
 */

export type RiskBand = 'cool' | 'mild' | 'warm' | 'hot';

export function getRiskBand(score: number): RiskBand {
  if (score >= 0.75) return 'hot';
  if (score >= 0.45) return 'warm';
  if (score >= 0.20) return 'mild';
  return 'cool';
}

export function getRiskBandLabel(score: number): string {
  const band = getRiskBand(score);
  if (band === 'hot') return 'Critical Heat';
  if (band === 'warm') return 'Elevated Heat';
  if (band === 'mild') return 'Guarded';
  return 'Cool / Low';
}

export function getRiskCssVars(score: number): { fg: string; bg: string; band: RiskBand } {
  const band = getRiskBand(score);
  return {
    band,
    fg: `var(--heat-${band})`,
    bg: `var(--heat-${band}-bg)`,
  };
}

/**
 * Exact OKLCH color string for Canvas rendering (d3-force subgraph) adapted to theme.
 */
export function riskHeatOklch(score: number, theme: 'light' | 'dark'): string {
  const p = Math.max(0, Math.min(1, score));
  // Hue sweeps from 210 (cool cyan-teal) -> 76 (amber gold) -> 26 (coral crimson)
  const hue = p < 0.5 ? 210 - p * 2 * (210 - 78) : 78 - (p - 0.5) * 2 * (78 - 26);
  const chroma = 0.115 + p * 0.095;
  const lightness = theme === 'dark' ? 0.73 - p * 0.05 : 0.50 + (1 - Math.abs(p - 0.5) * 2) * 0.08;
  return `oklch(${lightness.toFixed(3)} ${chroma.toFixed(3)} ${hue.toFixed(1)})`;
}
