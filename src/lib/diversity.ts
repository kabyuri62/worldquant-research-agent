// ============================================================
// Diversity Manager - Portfolio-aware correlation and fingerprinting
// Hybrid Persistence: PCA via DuckDB + Parquet data warehouse
// ============================================================

import { AlphaCandidate, DiversityMetrics, StylePremia, WQAlpha,
  AlphaArchetype, FactorExposure, FactorProfile, ReversalSignature, ReversalSource } from './types';
import { getDataWarehouse } from './persistence/data-warehouse';

interface AlphaFingerprint {
  fingerprint: string;
  expression: string;
  semanticEmbedding?: number[];
  category: string;
  style: StylePremia;
  structuralFingerprint?: StructuralFingerprint;
  factorProfile?: FactorProfile;
}

interface StructuralFingerprint {
  pattern: string;
  operators: string[];
  fields: string[];
  arity: string;
  operatorSequence: string[];
  fieldTransforms: Record<string, string[]>;
  operatorCategories: Record<string, string>;
}

const OPERATOR_CATEGORIES: Record<string, string> = {
  rank: 'normalization',
  ts_rank: 'normalization',
  normalize: 'normalization',
  zscore: 'normalization',
  scale: 'normalization',
  quantile: 'normalization',
  ts_mean: 'aggregation',
  ts_std_dev: 'aggregation',
  ts_sum: 'aggregation',
  ts_product: 'aggregation',
  ts_delta: 'difference',
  ts_delay: 'delay',
  ts_decay_linear: 'decay',
  ts_decay_exp: 'decay',
  ts_zscore: 'normalization',
  ts_scale: 'normalization',
  ts_corr: 'correlation',
  ts_covariance: 'correlation',
  ts_arg_max: 'extreme',
  ts_arg_min: 'extreme',
  ts_backfill: 'fill',
  ts_regression: 'regression',
  group_neutralize: 'group',
  group_rank: 'group',
  group_zscore: 'group',
  group_mean: 'group',
  group_scale: 'group',
  group_backfill: 'group',
  signed_power: 'transform',
  power: 'transform',
  abs: 'transform',
  log: 'transform',
  sqrt: 'transform',
  trade_when: 'conditional',
  if_else: 'conditional',
  bucket: 'bucket',
  vec_avg: 'vector',
  vec_sum: 'vector',
  winsorize: 'normalization',
  ts_quantile: 'normalization',
};

export class DiversityManager {
  private fingerprints: Map<string, AlphaFingerprint> = new Map();
  private alphaReturns: Map<string, number[]> = new Map(); // proxy returns
  private categoryCounts: Map<string, number> = new Map();
  private styleCounts: Map<string, number> = new Map();
  private maxCorrelation: number;
  private maxFieldOverlap: number;
  private maxPerCategory: number;
  private maxPerStyle: number;
  // Correlation feedback rolling queue (last 10 rejections, show last 3)
  private correlationFeedbackQueue: Array<{
    behavioralCategory: string;
    failureReason: string;
    similarity: number;
    timestamp: number;
    fields: string[];
    operators: string[];
  }> = [];

  // Archetype feedback queue for LLM prompt injection
  private archetypeFeedbackQueue: Array<{
    archetype: string;
    dominantFamily: string;
    dominantStrength: number;
    exposureSummary: string;
    condition: string;
    reversalInfo: string;
    timestamp: number;
  }> = [];
  private clusterCounter = 0;
  private alphaToCluster: Map<string, string> = new Map();
  // Track WQ baseline alpha IDs for refresh replacement
  private wqBaselineAlphaIds: Set<string> = new Set();
  private submittedBaselineIds: Set<string> = new Set();
  // Hard blacklist for expression signatures that slipped through and later proved too correlated.
  private blacklistedPatternSignatures: Set<string> = new Set();

  constructor(config: {
    maxCorrelation?: number;
    maxFieldOverlap?: number;
    maxPerCategory?: number;
    maxPerStyle?: number;
  } = {}) {
    this.maxCorrelation = config.maxCorrelation || 0.35;
    this.maxFieldOverlap = config.maxFieldOverlap || 0.5;
    this.maxPerCategory = config.maxPerCategory || 50;
    this.maxPerStyle = config.maxPerStyle || 30;
  }

  setMaxCorrelation(threshold: number): void {
    if (!Number.isFinite(threshold)) return;
    this.maxCorrelation = Math.min(0.8, Math.max(0.1, threshold));
  }

  // --- Alpha Fingerprinting ---

  addFingerprint(fingerprint: string, expression: string, category: string, style: StylePremia): void {
    const structuralFingerprint = this.extractStructuralFingerprint(expression);
    const factorProfile = this.classifyIntoFactorProfile(expression);
    this.fingerprints.set(fingerprint, {
      fingerprint,
      expression,
      category,
      style,
      structuralFingerprint,
      factorProfile,
    });

    // Update counts
    this.categoryCounts.set(category, (this.categoryCounts.get(category) || 0) + 1);
    this.styleCounts.set(style, (this.styleCounts.get(style) || 0) + 1);
  }

  isDuplicate(fingerprint: string): boolean {
    return this.fingerprints.has(fingerprint);
  }

  // --- Semantic Similarity ---

  computeSemanticSimilarity(expr1: string, expr2: string): number {
    // Simple Jaccard similarity on operator/field tokens
    const tokens1 = new Set(this.tokenize(expr1));
    const tokens2 = new Set(this.tokenize(expr2));

    const intersection = new Set([...tokens1].filter(t => tokens2.has(t)));
    const union = new Set([...tokens1, ...tokens2]);

    return union.size > 0 ? intersection.size / union.size : 0;
  }

  isSemanticallyRedundant(expression: string, threshold: number = 0.85): boolean {
    const newTokens = new Set(this.tokenize(expression));

    for (const fp of this.fingerprints.values()) {
      const existingTokens = new Set(this.tokenize(fp.expression));
      const intersection = new Set([...newTokens].filter(t => existingTokens.has(t)));
      const union = new Set([...newTokens, ...existingTokens]);
      const similarity = union.size > 0 ? intersection.size / union.size : 0;

      if (similarity >= threshold) return true;
    }

    return false;
  }

  private tokenize(expr: string): string[] {
    // Extract operators, data fields and window constants as tokens.
    const tokens: string[] = [];
    const opNames = new Set<string>();

    // Extract operators
    const opRegex = /\b([a-z_]+)\s*\(/g;
    let match;
    while ((match = opRegex.exec(expr)) !== null) {
      const op = match[1].toLowerCase();
      opNames.add(op);
      tokens.push(`op:${op}`);
    }

    // Extract identifiers used as fields (mostly lowercase FASTEXPR fields).
    const fieldRegex = /\b([a-zA-Z_][a-zA-Z0-9_]*)\b/g;
    const skip = new Set(['true', 'false', 'nan', 'none', 'and', 'or', 'not']);
    while ((match = fieldRegex.exec(expr)) !== null) {
      const ident = match[1].toLowerCase();
      if (skip.has(ident)) continue;
      if (opNames.has(ident)) continue;
      if (/^\d+$/.test(ident)) continue;
      tokens.push(`field:${ident}`);
    }

    // Extract numeric patterns (lookback windows)
    const numRegex = /,\s*(\d+)\s*[),]/g;
    while ((match = numRegex.exec(expr)) !== null) {
      tokens.push(`win:${match[1]}`);
    }

    return tokens;
  }

  private jaccardSimilarity<T>(a: Iterable<T>, b: Iterable<T>): number {
    const setA = new Set(a);
    const setB = new Set(b);
    if (setA.size === 0 && setB.size === 0) return 0;
    const intersection = [...setA].filter(x => setB.has(x)).length;
    const union = new Set([...setA, ...setB]).size;
    return union > 0 ? intersection / union : 0;
  }

  private normalizeExpressionForComparison(expression: string): string {
    return expression
      .toLowerCase()
      .replace(/\s+/g, '')
      .replace(/\d+(\.\d+)?/g, 'N')
      .replace(/"[^"]*"/g, '"S"')
      .replace(/'[^']*'/g, "'S'");
  }

  private trigramDiceSimilarity(a: string, b: string): number {
    if (!a || !b) return 0;
    const grams = (s: string): string[] => {
      if (s.length < 3) return [s];
      const out: string[] = [];
      for (let i = 0; i <= s.length - 3; i++) out.push(s.slice(i, i + 3));
      return out;
    };
    const ga = grams(a);
    const gb = grams(b);
    const counts = new Map<string, number>();
    for (const g of ga) counts.set(g, (counts.get(g) || 0) + 1);
    let shared = 0;
    for (const g of gb) {
      const c = counts.get(g) || 0;
      if (c > 0) {
        shared += 1;
        counts.set(g, c - 1);
      }
    }
    return (2 * shared) / (ga.length + gb.length);
  }

  // --- Structural Fingerprint (Phase 1) ---

  extractStructuralFingerprint(expression: string): StructuralFingerprint {
    const operators: string[] = [];
    const fields: string[] = [];
    const operatorSequence: string[] = [];
    const fieldTransforms: Record<string, string[]> = {};
    const operatorCategories: Record<string, string> = {};

    const opRegex = /\b([a-z_][a-z0-9_]*)\s*\(/g;
    let match;
    const stack: string[] = [];
    while ((match = opRegex.exec(expression)) !== null) {
      const op = match[1];
      operators.push(op);
      operatorSequence.push(op);
      operatorCategories[op] = OPERATOR_CATEGORIES[op] || 'custom';
      stack.push(op);
    }

    const fieldRegex = /\b([a-zA-Z_][a-zA-Z0-9_]*)\b/g;
    const operatorSet = new Set(operators.map(o => o.toLowerCase()));
    while ((match = fieldRegex.exec(expression)) !== null) {
      const token = match[1].toLowerCase();
      if (operatorSet.has(token)) continue;
      if (/^\d+$/.test(token)) continue;
      if (['true', 'false', 'nan', 'none', 'and', 'or', 'not'].includes(token)) continue;
      const field = token;
      if (!fields.includes(field)) fields.push(field);
      const currentOp = stack[stack.length - 1];
      if (currentOp) {
        if (!fieldTransforms[currentOp]) fieldTransforms[currentOp] = [];
        if (!fieldTransforms[currentOp].includes(field)) {
          fieldTransforms[currentOp].push(field);
        }
      }
    }

    const arity = this.detectArityDynamic(operatorSequence);
    const pattern = this.generatePatternSignatureDynamic(expression, operators);

    return {
      pattern,
      operators: [...new Set(operators)],
      fields: [...new Set(fields)],
      arity,
      operatorSequence,
      fieldTransforms,
      operatorCategories,
    };
  }

  private detectArityDynamic(operatorSequence: string[]): string {
    const hasBinaryOp = (expr: string): boolean => {
      return /[*+/-]/.test(expr);
    };
    
    const hasMultipleRanks = operatorSequence.filter(op => 
      op === 'rank' || op === 'ts_rank'
    ).length >= 2;

    if (hasMultipleRanks || operatorSequence.length >= 2) {
      return 'binary_combine';
    }
    return 'unary_chain';
  }

  private generatePatternSignatureDynamic(expression: string, operators: string[]): string {
    let sig = expression;
    
    const uniqueOps = [...new Set(operators)];
    for (const op of uniqueOps) {
      const regex = new RegExp(`${op}\\s*\\([^)]+\\)`, 'gi');
      sig = sig.replace(regex, `${op.toUpperCase()}(X)`);
    }

    sig = sig.replace(/volume/gi, 'VOL');
    sig = sig.replace(/returns/gi, 'RET');
    sig = sig.replace(/price/gi, 'PRC');
    sig = sig.replace(/close/gi, 'CLOSE');
    sig = sig.replace(/open/gi, 'OPEN');
    sig = sig.replace(/high/gi, 'HIGH');
    sig = sig.replace(/low/gi, 'LOW');
    sig = sig.replace(/\b[A-Z][a-zA-Z0-9_]+\b/g, (m) => m.length <= 3 ? m : 'FIELD');
    sig = sig.replace(/\d+/g, 'N');
    sig = sig.replace(/\s+/g, ' ').trim();
    
    return sig;
  }

  computeStructuralSimilarity(fp1: StructuralFingerprint, fp2: StructuralFingerprint): number {
    const opSet1 = new Set(fp1.operators);
    const opSet2 = new Set(fp2.operators);
    const opIntersection = [...opSet1].filter(o => opSet2.has(o));
    const opUnion = new Set([...fp1.operators, ...fp2.operators]);
    const opScore = opUnion.size > 0 ? opIntersection.length / opUnion.size : 0;

    const categories1 = new Set(Object.values(fp1.operatorCategories));
    const categories2 = new Set(Object.values(fp2.operatorCategories));
    const catIntersection = [...categories1].filter(c => categories2.has(c));
    const catUnion = new Set([...categories1, ...categories2]);
    const catScore = catUnion.size > 0 ? catIntersection.length / catUnion.size : 0;

    const fieldSet1 = new Set(fp1.fields);
    const fieldSet2 = new Set(fp2.fields);
    const fieldIntersection = [...fieldSet1].filter(f => fieldSet2.has(f));
    const fieldUnion = new Set([...fp1.fields, ...fp2.fields]);
    const fieldScore = fieldUnion.size > 0 ? fieldIntersection.length / fieldUnion.size : 0;

    let patternBonus = 0;
    if (fp1.arity === fp2.arity && fp1.arity !== 'unary_chain') {
      patternBonus = 0.15;
    }

    if (opScore >= 0.6 && fieldScore >= 0.6) {
      return Math.min(1.0, opScore * 0.35 + catScore * 0.2 + fieldScore * 0.3 + patternBonus);
    }

    return opScore * 0.3 + catScore * 0.2 + fieldScore * 0.5;
  }

  // --- PCA-based Pre-Simulation Diversity ---

  addProxyReturns(fingerprint: string, returns: number[]): void {
    this.alphaReturns.set(fingerprint, returns);
  }

  computePCACoverage(newReturns: number[]): number {
    const existingReturnArrays = Array.from(this.alphaReturns.values());
    if (existingReturnArrays.length < 3) return 1.0;

    const multiMetrics = existingReturnArrays.map(existing => {
      return this.computeMultiMetricCorrelation(newReturns, existing);
    });

    const combinedScores = multiMetrics.map(m => {
      const combined = (Math.abs(m.pearson) * 0.3) +
        (Math.abs(m.spearman) * 0.3) +
        (m.maxRolling * 0.25) +
        (m.avgRolling * 0.15);
      return combined * (0.5 + m.stability * 0.5);
    });

    combinedScores.sort((a, b) => b - a);
    const top3Avg = combinedScores.slice(0, 3).reduce((s, c) => s + c, 0) / Math.min(3, combinedScores.length);

    return Math.min(1.0, top3Avg);
  }

  isCorrelatedWithPortfolio(newReturns: number[], threshold?: number): boolean {
    const coverage = this.computePCACoverage(newReturns);
    return coverage >= (threshold || this.maxCorrelation);
  }

  private computeCorrelation(a: number[], b: number[]): number {
    if (a.length !== b.length || a.length === 0) return 0;

    const n = a.length;
    const meanA = a.reduce((s, v) => s + v, 0) / n;
    const meanB = b.reduce((s, v) => s + v, 0) / n;

    let covAB = 0, varA = 0, varB = 0;
    for (let i = 0; i < n; i++) {
      const da = a[i] - meanA;
      const db = b[i] - meanB;
      covAB += da * db;
      varA += da * da;
      varB += db * db;
    }

    const denom = Math.sqrt(varA * varB);
    return denom > 0 ? covAB / denom : 0;
  }

  private computeSpearmanCorrelation(a: number[], b: number[]): number {
    if (a.length !== b.length || a.length < 4) return 0;

    const rank = (arr: number[]): number[] => {
      const sorted = arr.map((v, i) => ({ v, i })).sort((x, y) => x.v - y.v);
      const ranks = new Array(arr.length);
      for (let i = 0; i < sorted.length; ) {
        let j = i;
        while (j < sorted.length && sorted[j].v === sorted[i].v) j++;
        const r = (i + j + 1) / 2;
        for (let k = i; k < j; k++) ranks[sorted[k].i] = r;
        i = j;
      }
      return ranks;
    };

    const rankA = rank(a);
    const rankB = rank(b);
    return this.computeCorrelation(rankA, rankB);
  }

  private computeRollingCorrelation(a: number[], b: number[], windowSize: number = 30): number[] {
    if (a.length !== b.length || a.length < windowSize * 2) return [0];

    const correlations: number[] = [];
    for (let i = 0; i <= a.length - windowSize; i++) {
      const sliceA = a.slice(i, i + windowSize);
      const sliceB = b.slice(i, i + windowSize);
      correlations.push(this.computeCorrelation(sliceA, sliceB));
    }
    return correlations;
  }

  private computeMultiMetricCorrelation(a: number[], b: number[]): {
    pearson: number;
    spearman: number;
    maxRolling: number;
    avgRolling: number;
    stability: number;
  } {
    const pearson = this.computeCorrelation(a, b);
    const spearman = this.computeSpearmanCorrelation(a, b);
    const rolling = this.computeRollingCorrelation(a, b, Math.min(30, Math.floor(a.length / 3)));

    const maxRolling = rolling.length > 0 ? Math.max(...rolling.map(r => Math.abs(r))) : 0;
    const avgRolling = rolling.length > 0 ? rolling.reduce((s, r) => s + Math.abs(r), 0) / rolling.length : 0;

    let stability = 1;
    if (rolling.length > 1) {
      const mean = avgRolling;
      const variance = rolling.reduce((s, r) => s + Math.pow(Math.abs(r) - mean, 2), 0) / rolling.length;
      const std = Math.sqrt(variance);
      stability = Math.max(0, Math.min(1, 1 - std / (Math.abs(mean) + 0.001)));
    }

    return { pearson, spearman, maxRolling, avgRolling, stability };
  }

  /**
   * PCA-based Pre-Simulation Correlation Prediction.
   * Now uses in-memory Jaccard similarity against submitted WQ alphas
   * instead of DuckDB (which required static proxy data never populated).
   */
    async evaluateCandidateWithPCA(candidate: AlphaCandidate): Promise<{
      accepted: boolean;
      reasons: string[];
      diversityScore: number;
      pcaCoverage: number;
      pcaRecommendation: string;
      topMatches: Array<{ clusterId: string; similarity: number }>;
    }> {
      const baseResult = this.evaluateCandidate(candidate);

      if (!baseResult.accepted) {
        // Pipe Layer-1 rejections into correlation feedback so LLM learns what to avoid
        this.recordCorrelationRejection(
          candidate,
          { pcaCoverage: 1, topMatches: [] },
          {
            fields: this.extractStructuralFingerprint(candidate.expression).fields,
            operators: this.extractStructuralFingerprint(candidate.expression).operators,
          }
        );
        return {
          ...baseResult,
          pcaCoverage: 0,
          pcaRecommendation: 'PCA analysis not available',
          topMatches: [],
        };
      }

      if (baseResult.accepted) {
       const submittedResult = this.evaluateCandidateWithSubmittedAlphas(candidate);
       if (!submittedResult.accepted) {
         return {
           ...baseResult,
           accepted: false,
           reasons: [
             ...baseResult.reasons,
             submittedResult.rejectionReason || 'Rejected by submitted-alpha similarity guard',
             `Correlated with existing portfolio patterns (avg: ${(submittedResult.averageSimilarity * 100).toFixed(1)}%)`,
           ],
           diversityScore: Math.max(0, 1 - submittedResult.averageSimilarity),
           pcaCoverage: submittedResult.averageSimilarity,
           pcaRecommendation: `Similar to ${submittedResult.topMatches.map(m => `${m.clusterId} (${(m.similarity * 100).toFixed(0)}%)`).join(', ')}`,
           topMatches: submittedResult.topMatches,
         };
       }

       return {
         ...baseResult,
         pcaCoverage: submittedResult.averageSimilarity,
         pcaRecommendation: `Low correlation with portfolio (avg: ${(submittedResult.averageSimilarity * 100).toFixed(1)}%)`,
         topMatches: submittedResult.topMatches,
       };
     }

     return {
       ...baseResult,
       pcaCoverage: 0,
       pcaRecommendation: 'PCA analysis not available',
       topMatches: [],
     };
   }

  /**
   * Load submitted alpha correlations from WQ BRAIN API.
   * Uses the user's active submitted alphas as the correlation baseline
   * instead of static DuckDB proxy data.
   *
   * On refresh calls (when wqBaselineAlphaIds is non-empty), replaces
   * the old baseline to avoid stale entries.
   */
  async loadSubmittedAlphaCorrelations(alphas: WQAlpha[]): Promise<void> {
    if (this.wqBaselineAlphaIds.size > 0) {
      for (const id of this.wqBaselineAlphaIds) {
        this.fingerprints.delete(id);
      }
      this.wqBaselineAlphaIds.clear();
    }
    this.submittedBaselineIds.clear();

    for (const alpha of alphas) {
      this.fingerprints.set(alpha.id, {
        fingerprint: alpha.id,
        expression: alpha.code,
        category: this.classifyCategory(alpha.code),
        style: this.classifyStyle(alpha.code),
        structuralFingerprint: this.extractStructuralFingerprint(alpha.code),
        factorProfile: this.classifyIntoFactorProfile(alpha.code),
      });
      this.wqBaselineAlphaIds.add(alpha.id);
      this.submittedBaselineIds.add(alpha.id);
    }
  }

/**
    * Evaluate a candidate against ALL submitted alphas.
    * Layer 1: Factor-profile gate (archetype + exposure overlap).
    * Layer 2: Existing syntactic similarity checks (fallback).
    */
   evaluateCandidateWithSubmittedAlphas(candidate: AlphaCandidate): {
     accepted: boolean;
     averageSimilarity: number;
     topMatches: Array<{ clusterId: string; similarity: number }>;
     rejectionReason?: string;
   } {
     const similarities: Array<{ alphaId: string; clusterId: string; similarity: number }> = [];
     const hardThreshold = this.maxCorrelation;

     if (this.submittedBaselineIds.size === 0) {
       return {
         accepted: false,
         averageSimilarity: 1,
         topMatches: [],
         rejectionReason: 'Submitted-alpha baseline unavailable; refusing to simulate without correlation reference set',
       };
     }

     const candidateProfile = this.classifyIntoFactorProfile(candidate.expression);
     const candidateStructural = this.extractStructuralFingerprint(candidate.expression);
     const normalizedCandidate = this.normalizeExpressionForComparison(candidate.expression);

     for (const alphaId of this.submittedBaselineIds) {
       const fp = this.fingerprints.get(alphaId);
       if (!fp) continue;
       if (fp.fingerprint === candidate.fingerprint) continue;

       const submittedProfile = fp.factorProfile;
       const clusterId = this.getOrCreateClusterId(alphaId);

       // ═════════════════════════════════════════════════════════
       // FACTOR-PROFILE GATE (pre-syntactic)
       // ═════════════════════════════════════════════════════════

       if (submittedProfile) {
         const cStr = candidateProfile.dominantStrength;
         const sStr = submittedProfile.dominantStrength;

         // CONDITION A: same archetype, strong dominant, ratio > 0.80
         if (candidateProfile.archetype === submittedProfile.archetype
             && cStr > 0.70
             && Math.min(cStr, sStr) / Math.max(cStr, sStr) > 0.80) {
           return this.buildFactorRejection(candidate, candidateProfile, fp, submittedProfile,
             'CONDITION_A',
             `Same archetype (${candidateProfile.archetype}), dominant ratio ${(Math.min(cStr, sStr) / Math.max(cStr, sStr) * 100).toFixed(0)}% > 80%, strength ${(cStr * 100).toFixed(0)}% > 70%`,
             clusterId, cStr);
         }

         // CONDITION B: same reversal family + log-distance < 1.0 + domOverlap > 0.70
         if (candidateProfile.dominantFamily === 'REVERSAL'
             && submittedProfile.dominantFamily === 'REVERSAL'
             && candidateProfile.reversalSignature
             && submittedProfile.reversalSignature) {
           const cLb = candidateProfile.reversalSignature.lookback;
           const sLb = submittedProfile.reversalSignature.lookback;
           const logDist = Math.abs(Math.log(cLb) - Math.log(sLb));
           const domOverlap = Math.min(cStr, sStr) / Math.max(cStr, sStr);
           if (logDist < 1.0 && domOverlap > 0.70) {
             return this.buildFactorRejection(candidate, candidateProfile, fp, submittedProfile,
               'CONDITION_B',
               `Same reversal family, log-distance ${logDist.toFixed(2)} < 1.0, domOverlap ${(domOverlap * 100).toFixed(0)}% > 70%`,
               clusterId, cStr);
           }
         }

         // CONDITION C: child-level overlap > 0.65
         const childOverlap = this.computeExposureOverlap(
           candidateProfile.exposures, submittedProfile.exposures, 'child');
         if (childOverlap > 0.65) {
           return this.buildFactorRejection(candidate, candidateProfile, fp, submittedProfile,
             'CONDITION_C',
             `Child-level overlap ${(childOverlap * 100).toFixed(1)}% > 65%`,
             clusterId, cStr);
         }
       }

       // ═════════════════════════════════════════════════════════
       // EXISTING SYNTACTIC CHECKS (unchanged fallback)
       // ═════════════════════════════════════════════════════════

       const semantic = this.computeSemanticSimilarity(candidate.expression, fp.expression);
       const structural = fp.structuralFingerprint
         ? this.computeStructuralSimilarity(candidateStructural, fp.structuralFingerprint)
         : 0;
       const candidateOps = candidateStructural.operators;
       const baselineOps = fp.structuralFingerprint?.operators || [];
       const candidateFields = candidateStructural.fields;
       const baselineFields = fp.structuralFingerprint?.fields || [];
       const operatorOverlap = this.jaccardSimilarity(candidateOps, baselineOps);
       const fieldOverlap = this.jaccardSimilarity(candidateFields, baselineFields);

       const normalizedBaseline = this.normalizeExpressionForComparison(fp.expression);
       const normalizedSimilarity = this.trigramDiceSimilarity(normalizedCandidate, normalizedBaseline);

       const similarity = Math.min(
         1,
         semantic * 0.4 +
         structural * 0.3 +
         operatorOverlap * 0.15 +
         fieldOverlap * 0.15
       );

       if (similarity >= hardThreshold || normalizedSimilarity >= hardThreshold) {
         similarities.push({ alphaId, clusterId, similarity });
         return {
           accepted: false,
           averageSimilarity: similarity,
           topMatches: [{ clusterId, similarity }],
           rejectionReason:
             `Correlated with ${clusterId} (${(similarity * 100).toFixed(1)}%) — hard limit is ${(hardThreshold * 100).toFixed(1)}%`,
         };
       }
       similarities.push({ alphaId, clusterId, similarity });
     }

     similarities.sort((a, b) => b.similarity - a.similarity);

     return {
       accepted: true,
       averageSimilarity: similarities.length > 0 ? similarities[0].similarity : 0,
       topMatches: similarities.slice(0, 3).map(s => ({ clusterId: s.clusterId, similarity: s.similarity })),
     };
   }

  /**
   * Compute auto-correlation matrix for all tickers (via DuckDB).
   * Used for momentum signal quality assessment.
   */
  async computeAutoCorrelations(lag: number = 1): Promise<Array<{ ticker: string; auto_corr: number }>> {
    try {
      const warehouse = await getDataWarehouse();
      if (warehouse.isConnectedToWarehouse()) {
        const results = await warehouse.computeAutoCorrelations(lag);
        return results.map(r => ({ ticker: r.ticker, auto_corr: r.auto_corr_1d }));
      }
    } catch {
      // DuckDB not available
    }
    return [];
  }

  // --- Category and Style Budgets ---

  canAcceptCategory(category: string): boolean {
    const count = this.categoryCounts.get(category) || 0;
    return count < this.maxPerCategory;
  }

  canAcceptStyle(style: StylePremia): boolean {
    const count = this.styleCounts.get(style) || 0;
    return count < this.maxPerStyle;
  }

  // --- Overall Diversity Check ---

  evaluateCandidate(candidate: AlphaCandidate): {
    accepted: boolean;
    reasons: string[];
    diversityScore: number;
  } {
    const reasons: string[] = [];
    let score = 1.0;

    // Hard blacklist check for previously rejected near-duplicate signatures.
    const patternSignature = this.extractPatternSignature(candidate.expression);
    if (this.blacklistedPatternSignatures.has(patternSignature)) {
      reasons.push('Pattern signature is blacklisted due to prior high-correlation rejection');
      score -= 0.8;
    }

    // Check fingerprint duplicate
    if (this.isDuplicate(candidate.fingerprint)) {
      reasons.push('Duplicate fingerprint detected');
      score -= 0.5;
    }

    // Check semantic redundancy
    if (this.isSemanticallyRedundant(candidate.expression)) {
      reasons.push('Semantically redundant with existing alpha');
      score -= 0.3;
    }

    // Check field-overlap against all fingerprints using hard threshold
    const candidateFields = this.extractStructuralFingerprint(candidate.expression).fields;
    const candidateFieldSet = new Set(candidateFields.map(f => f.toLowerCase()));
    for (const [, fp] of this.fingerprints) {
      if (!fp || fp.fingerprint === candidate.fingerprint) continue;
      const fpFields = fp.structuralFingerprint?.fields || this.extractStructuralFingerprint(fp.expression).fields;
      const fpFieldSet = new Set(fpFields.map(f => f.toLowerCase()));
      const intersection = [...candidateFieldSet].filter(f => fpFieldSet.has(f));
      const union = new Set([...candidateFieldSet, ...fpFieldSet]);
      const fieldJaccard = union.size > 0 ? intersection.length / union.size : 0;
      if (fieldJaccard >= this.maxFieldOverlap) {
        reasons.push(
          `Fields {${intersection.join(', ')}} overlap ${(fieldJaccard * 100).toFixed(0)}% with existing alpha — hard limit is ${(this.maxFieldOverlap * 100).toFixed(0)}%`
        );
        score -= 0.3;
        break;
      }
    }

    // Categorize candidate
    const category = this.classifyCategory(candidate.expression);
    const style = this.classifyStyle(candidate.expression);

    // Check category budget
    if (!this.canAcceptCategory(category)) {
      reasons.push(`Category '${category}' budget exceeded (${this.maxPerCategory} max)`);
      score -= 0.2;
    }

    // Check style budget
    if (!this.canAcceptStyle(style)) {
      reasons.push(`Style '${style}' budget exceeded (${this.maxPerStyle} max)`);
      score -= 0.2;
    }

    return {
      accepted: reasons.length === 0,
      reasons,
      diversityScore: Math.max(0, score),
    };
  }

  private classifyCategory(expression: string): string {
    const lower = expression.toLowerCase();

    if (/fundamental|cashflow|revenue|earnings|debt|assets|equity/i.test(lower)) return 'Fundamental';
    if (/price|close|open|high|low|volume|returns/i.test(lower)) return 'Price-Volume';
    if (/news|sentiment|analyst|estimate|revision/i.test(lower)) return 'Sentiment-News';
    if (/model|score|rating/i.test(lower)) return 'Model-Based';
    if (/volatility|std_dev|skew|kurtosis/i.test(lower)) return 'Risk-Volatility';
    if (/sector|industry|group_|market/i.test(lower)) return 'Classification';

    return 'Other';
  }

  private classifyStyle(expression: string): StylePremia {
    const lower = expression.toLowerCase();

    if (/value|book|pe_ratio|pb_ratio|cashflow/i.test(lower)) return 'value';
    if (/momentum|ts_delta|ts_returns|ts_rank|trend/i.test(lower)) return 'momentum';
    if (/yield|dividend|carry/i.test(lower)) return 'carry';
    if (/defensive|low_vol|min|max_drawdown/i.test(lower)) return 'defensive';
    if (/sentiment|news|analyst/i.test(lower)) return 'sentiment';
    if (/volatility|std_dev|kurtosis|entropy/i.test(lower)) return 'volatility';
    if (/quality|earnings|accrual|roic/i.test(lower)) return 'quality';

    return 'momentum'; // default
  }

  // --- Metrics ---

  getMetrics(): DiversityMetrics {
    return {
      totalCandidates: this.fingerprints.size,
      acceptedCandidates: this.fingerprints.size,
      discardedDuplicates: 0, // tracked externally
      discardedCorrelated: 0, // tracked externally
      averagePairwiseCorrelation: this.computeAveragePairwiseCorrelation(),
      pcaCoverage: this.computeAggregateCoverage(),
      categoryDistribution: Object.fromEntries(this.categoryCounts),
      styleDistribution: Object.fromEntries(this.styleCounts),
    };
  }

  private computeAveragePairwiseCorrelation(): number {
    const returns = Array.from(this.alphaReturns.values());
    if (returns.length < 2) return 0;

    let totalCorr = 0;
    let count = 0;

    for (let i = 0; i < Math.min(returns.length, 50); i++) {
      for (let j = i + 1; j < Math.min(returns.length, 50); j++) {
        totalCorr += Math.abs(this.computeCorrelation(returns[i], returns[j]));
        count++;
      }
    }

    return count > 0 ? totalCorr / count : 0;
  }

  private computeAggregateCoverage(): number {
    const returns = Array.from(this.alphaReturns.values());
    if (returns.length < 3) return 1.0;
    return this.computeAveragePairwiseCorrelation();
  }

  getStyleCounts(): Record<string, number> {
    return Object.fromEntries(this.styleCounts);
  }

  getCategoryCounts(): Record<string, number> {
    return Object.fromEntries(this.categoryCounts);
  }

  // --- Correlation Feedback Loop (Rolling Summary) ---

/**
   * Record a correlation rejection for use as LLM feedback.
   * Uses behavioral categories instead of alpha IDs to prevent leaking.
   */
  recordCorrelationRejection(
    candidate: AlphaCandidate,
    result: {
      pcaCoverage: number;
      topMatches: Array<{ clusterId: string; similarity: number }>;
    },
    extra?: {
      fields?: string[];
      operators?: string[];
    }
  ): void {
    const behavioralCategory = this.determineBehavioralCategory(candidate.expression);
    const failureReason = this.determineFailureReason(candidate);
    const structuralFp = this.extractStructuralFingerprint(candidate.expression);

    this.correlationFeedbackQueue.push({
      behavioralCategory,
      failureReason,
      similarity: result.pcaCoverage,
      timestamp: Date.now(),
      fields: extra?.fields || structuralFp.fields,
      operators: extra?.operators || structuralFp.operators,
    });

    if (this.correlationFeedbackQueue.length > 10) {
      this.correlationFeedbackQueue.shift();
    }
  }

  private determineBehavioralCategory(expression: string): string {
    const lower = expression.toLowerCase();
    const structural = this.extractStructuralFingerprint(expression);
    const ops = new Set(structural.operators.map(o => o.toLowerCase()));

    if (ops.has('ts_rank') || ops.has('rank') || ops.has('quantile')) {
      return 'rank_based';
    }
    if (ops.has('ts_delta') || ops.has('ts_returns')) {
      return 'momentum_timing';
    }
    if (ops.has('ts_mean') || ops.has('ts_std_dev') || ops.has('ts_sum')) {
      return 'aggregation';
    }
    if (ops.has('group_neutralize') || ops.has('group_zscore')) {
      return 'group_normalized';
    }
    if (ops.has('ts_corr') || ops.has('ts_covariance')) {
      return 'cross_correlation';
    }
    if (/volume|close|price|returns/i.test(lower)) {
      return 'price_volume_driven';
    }
    if (/sentiment|news|analyst/i.test(lower)) {
      return 'sentiment_driven';
    }

    return 'structural';
  }

  private determineFailureReason(candidate: AlphaCandidate): string {
    const structural = this.extractStructuralFingerprint(candidate.expression);
    const candidateOps = new Set(structural.operators.map(o => o.toLowerCase()));
    const candidateFields = new Set(structural.fields.map(f => f.toLowerCase()));

    if (candidateOps.size <= 1) {
      return 'single_operator_repetition';
    }
    if (candidateFields.size === 1) {
      return 'same_data_field_dependency';
    }
    if (candidateOps.has('rank') && candidateOps.has('ts_rank')) {
      return 'redundant_normalization';
    }
    if (candidateOps.has('ts_mean') && candidateOps.has('ts_delta')) {
      return 'mean_reversion_timing';
    }

    return 'operator_field_pattern_match';
  }

  getOrCreateClusterId(alphaId: string): string {
    if (!this.alphaToCluster.has(alphaId)) {
      this.clusterCounter++;
      const clusterLetter = String.fromCharCode(65 + (this.clusterCounter - 1) % 26);
      this.alphaToCluster.set(alphaId, `Cluster-${clusterLetter}`);
    }
    return this.alphaToCluster.get(alphaId)!;
  }

  /**
   * Extract a categorized structural signature from an expression.
   * Format: "S{2ts+2cs}×D{fundamental+price/vol}"
   * Purpose: Guide LLM toward successful operator-category × data-domain combinations
   * without exposing the exact expression.
   *
   * Extraction strategy:
   * - Operators are classified into categories (time-series, cross-sectional, group, control flow, vector)
   * - Data fields are classified into domains (fundamental, price/vol, analyst, news/sentiment, options, universe)
   * - Output is a count of unique operators per category × detected data domains
   */
  extractPatternSignature(expression: string): string {
    const timeSeriesOps = new Set(['ts_delta','ts_mean','ts_decay_linear','ts_rank','ts_zscore','ts_regression','ts_delay','ts_backfill','ts_std_dev','ts_skewness','ts_kurtosis','ts_entropy','ts_moment','ts_av_diff','ts_ir','ts_returns','ts_min','ts_arg_max','ts_arg_min','ts_sum','ts_corr']);
    const crossSectionalOps = new Set(['rank','zscore','normalize','winsorize','scale']);
    const groupOps = new Set(['group_rank','group_neutralize','group_zscore','group_backfill','group_mean']);
    const controlFlowOps = new Set(['trade_when','if_else','bucket','hump','signed_power','sigmoid','power']);
    const vectorOps = new Set(['vec_avg','vec_count','vec_sum']);

    const opRegex = /\b([a-z_][a-z0-9_]*)\s*\(/g;
    const operators: string[] = [];
    let match;
    while ((match = opRegex.exec(expression)) !== null) {
      operators.push(match[1]);
    }

    const uniqueOps = [...new Set(operators)];
    let tsCount = 0, csCount = 0, gCount = 0, cfCount = 0;
    for (const op of uniqueOps) {
      if (timeSeriesOps.has(op)) tsCount++;
      else if (crossSectionalOps.has(op)) csCount++;
      else if (groupOps.has(op)) gCount++;
      else if (controlFlowOps.has(op)) cfCount++;
    }

    const parts: string[] = [];
    if (tsCount > 0) parts.push(`${tsCount}ts`);
    if (csCount > 0) parts.push(`${csCount}cs`);
    if (gCount > 0) parts.push(`${gCount}grp`);
    if (cfCount > 0) parts.push(`${cfCount}cf`);

    // Detect data domains
    const fieldDomains: string[] = [];
    const lower = expression.toLowerCase();
    if (/\b(cashflow_op|assets|debt_lt|ebit|capex|sharesout|sales_growth|revenue|earnings|book_value|roe|gross_margin|enterprise_value|operating_income|accruals|retained_earnings|interest_expense|ebitda|pe_ratio|pb_ratio)\b/.test(lower))
      fieldDomains.push('fundamental');
    if (/\b(close|open|high|low|volume|returns|vwap|adv20)\b/.test(lower))
      fieldDomains.push('price/vol');
    if (/\b(cap|market|sector|industry|subindustry)\b/.test(lower))
      fieldDomains.push('universe');
    if (/\b(est_eps|etz_eps|est_cashflow_op|est_capex)\b/.test(lower))
      fieldDomains.push('analyst');
    if (/\b(news_pct|news_max|nws12|scl15|scl12)\b/.test(lower))
      fieldDomains.push('news/sentiment');
    if (/\b(implied_volatility|pcr_oi)\b/.test(lower))
      fieldDomains.push('options');

    const opDesc = parts.join('+') || `${uniqueOps.slice(0, 2).join('+')}`;
    const fieldDesc = fieldDomains.join('+') || 'mixed';

    return `S{${opDesc}}×D{${fieldDesc}}`;
  }

/**
    * Return a compact summary of recent correlation rejections for LLM prompts.
    * Uses behavioral categories only - no alpha IDs or operator details exposed.
    */
  getCorrelationSummary(): string {
    if (this.correlationFeedbackQueue.length === 0) return '';

    const recent = this.correlationFeedbackQueue.slice(-3);
    const lines = recent.map(r => {
      const categoryLabel = this.getBehavioralCategoryLabel(r.behavioralCategory);
      const reasonLabel = this.getFailureReasonLabel(r.failureReason);
      const fieldStr = r.fields.length > 0 ? ` fields [${[...new Set(r.fields)].slice(0, 4).join(', ')}]` : '';
      const opStr = r.operators.length > 0 ? ` using ${[...new Set(r.operators)].slice(0, 3).join(', ')}` : '';
      return `${categoryLabel}${opStr}${fieldStr} — ${(r.similarity * 100).toFixed(0)}% similar`;
    });

    return `\n## Recent Correlation Rejections:\n${lines.join('\n')}\nAvoid these field+operator combinations. Try different data domains or operator types.`;
  }

  private getBehavioralCategoryLabel(category: string): string {
    const labels: Record<string, string> = {
      rank_based: 'Rank-based',
      momentum_timing: 'Momentum timing',
      aggregation: 'Time-series aggregation',
      group_normalized: 'Group-normalized',
      cross_correlation: 'Cross-correlation',
      price_volume_driven: 'Price/volume-driven',
      sentiment_driven: 'Sentiment-driven',
      structural: 'Structural',
    };
    return labels[category] || 'Mixed';
  }

  private getFailureReasonLabel(reason: string): string {
    const labels: Record<string, string> = {
      single_operator_repetition: 'repeated operator',
      same_data_field_dependency: 'same data field',
      redundant_normalization: 'redundant normalization',
      mean_reversion_timing: 'mean-reversion timing',
      operator_field_pattern_match: 'similar operator-field pattern',
    };
    return labels[reason] || 'pattern match';
  }

  blacklistExpressionPattern(expression: string): string {
    const signature = this.extractPatternSignature(expression);
    if (signature) {
      this.blacklistedPatternSignatures.add(signature);
    }
    return signature;
  }

  /**
   * Return blacklisted pattern signatures as readable text for LLM prompts.
   * These are expression patterns that passed simulation but failed the hard
   * post-simulation correlation gate — the LLM must avoid regenerating them.
   */
  getBlacklistedPatternSummary(): string {
    if (this.blacklistedPatternSignatures.size === 0) return '';
    const entries = [...this.blacklistedPatternSignatures].slice(-5);
    return `\n## Blacklisted Expression Patterns (previously correlated):\n${entries.map(s => `- ${s}`).join('\n')}\nDo NOT regenerate these patterns.\n`;
  }

  // ═══════════════════════════════════════════════════════════════
  // FACTOR-PROFILE CLASSIFIER
  // ═══════════════════════════════════════════════════════════════

  /**
   * Recursively decompose an expression into independent signal components.
   * Component boundaries: top-level +, -, * ;  if_else/trade_when signal branches.
   * Normalization wrappers (rank, zscore, etc.) are stripped.
   */
  private extractSignalComponents(expr: string): string[] {
    let clean = expr.trim();
    if (!clean) return [];

    // Strip outer normalization wrappers
    const wrapperRegex = /^(rank|zscore|normalize|scale|winsorize|ts_rank|ts_zscore|ts_scale)\s*\(/i;
    while (wrapperRegex.test(clean) && this.balancedParens(clean)) {
      const openIdx = clean.indexOf('(');
      clean = clean.slice(openIdx + 1, -1).trim();
    }

    // Handle if_else(cond, then, else) → extract then-branch
    const ieMatch = clean.match(/^if_else\s*\(/i);
    if (ieMatch) {
      const args = this.splitTopLevelArgs(clean);
      if (args.length >= 2) {
        return this.extractSignalComponents(args[1]);
      }
      return [clean];
    }

    // Handle trade_when(cond, signal, fallback) → extract signal branch
    const twMatch = clean.match(/^trade_when\s*\(/i);
    if (twMatch) {
      const args = this.splitTopLevelArgs(clean);
      if (args.length >= 2) {
        return this.extractSignalComponents(args[1]);
      }
      return [clean];
    }

    // Split at top-level +, -, *
    const parts = this.splitAtTopLevel(clean, ['+', '-', '*']);
    if (parts.length <= 1) return [clean];

    const result: string[] = [];
    for (const p of parts) {
      const trimmed = p.trim();
      if (trimmed) result.push(...this.extractSignalComponents(trimmed));
    }
    return result.length > 0 ? result : [clean];
  }

  /** Check if a function-like string has balanced parentheses */
  private balancedParens(s: string): boolean {
    let depth = 0;
    for (const c of s) {
      if (c === '(') depth++;
      if (c === ')') depth--;
      if (depth < 0) return false;
    }
    return depth === 0;
  }

  /** Split at top-level delimiters (parenthesis-aware) */
  private splitAtTopLevel(s: string, delimiters: string[]): string[] {
    const parts: string[] = [];
    let depth = 0;
    let current = '';
    const isDelim = (c: string) => delimiters.includes(c);

    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (c === '(') depth++;
      else if (c === ')') depth--;
      if (depth === 0 && isDelim(c)) {
        const trimmed = current.trim();
        if (trimmed && !isDelim(trimmed)) parts.push(trimmed);
        current = '';
      } else {
        current += c;
      }
    }
    const trimmed = current.trim();
    if (trimmed) parts.push(trimmed);
    return parts;
  }

  /** Split function arguments at top-level commas */
  private splitTopLevelArgs(fnCall: string): string[] {
    const openIdx = fnCall.indexOf('(');
    if (openIdx === -1) return [];
    const closeIdx = this.findMatchingClose(fnCall, openIdx);
    if (closeIdx === -1) return [];
    const inner = fnCall.slice(openIdx + 1, closeIdx);
    const args: string[] = [];
    let depth = 0;
    let current = '';
    for (const c of inner) {
      if (c === '(') depth++;
      else if (c === ')') depth--;
      if (c === ',' && depth === 0) {
        args.push(current.trim());
        current = '';
      } else {
        current += c;
      }
    }
    if (current.trim()) args.push(current.trim());
    return args;
  }

  /** Find the closing parenthesis matching the opening at openIdx */
  private findMatchingClose(s: string, openIdx: number): number {
    let depth = 1;
    for (let i = openIdx + 1; i < s.length; i++) {
      if (s[i] === '(') depth++;
      if (s[i] === ')') depth--;
      if (depth === 0) return i;
    }
    return -1;
  }

  /**
   * Classify a single signal component into factor evidence scores.
   * Returns a map of factor → evidence weight, plus reversal timing if applicable.
   */
  private classifyComponent(expr: string): {
    scores: Map<string, number>;
    reversalLookback?: number;
    reversalSource?: ReversalSource;
  } {
    const lower = expr.toLowerCase();
    const scores = new Map<string, number>();
    let reversalLookback: number | undefined;
    let reversalSource: ReversalSource | undefined;
    const hasCloseSrc: boolean[] = [];
    const hasRetSrc: boolean[] = [];

    const addEvidence = (factor: string, weight: number) =>
      scores.set(factor, (scores.get(factor) || 0) + weight);

    // ── REVERSAL patterns ──

    // ts_delta on close/returns/ret
    const tdMatch = lower.match(/ts_delta\s*\(\s*(close|returns|ret)\s*,\s*(\d+)/);
    if (tdMatch) {
      addEvidence('REVERSAL', 6);
      const lb = parseInt(tdMatch[2]);
      reversalLookback = reversalLookback !== undefined ? Math.min(reversalLookback, lb) : lb;
      if (tdMatch[1] === 'close') hasCloseSrc.push(true);
      else hasRetSrc.push(true);
    }

    // ts_rank on returns
    const trMatch = lower.match(/ts_rank\s*\(\s*returns\s*,\s*(\d+)/);
    if (trMatch) {
      addEvidence('REVERSAL', 4);
      const lb = parseInt(trMatch[1]);
      reversalLookback = reversalLookback !== undefined ? Math.min(reversalLookback, lb) : lb;
      hasRetSrc.push(true);
    }

    // ts_zscore on returns
    const tzMatch = lower.match(/ts_zscore\s*\(\s*returns\s*,\s*(\d+)/);
    if (tzMatch) {
      addEvidence('REVERSAL', 4);
      const lb = parseInt(tzMatch[1]);
      reversalLookback = reversalLookback !== undefined ? Math.min(reversalLookback, lb) : lb;
      hasRetSrc.push(true);
    }

    // close/ts_mean(close, N)  or  close < ts_mean(close, N)
    const cmMatch = lower.match(/(?:close\s*[\/<]\s*)ts_mean\s*\(\s*close\s*,\s*(\d+)/);
    if (cmMatch) {
      addEvidence('REVERSAL', 4);
      const lb = parseInt(cmMatch[1]);
      reversalLookback = reversalLookback !== undefined ? Math.min(reversalLookback, lb) : lb;
      hasCloseSrc.push(true);
    }

    // returns/(ts_stddev|ts_mean)(returns, N)
    const rsMatch = lower.match(/returns\s*\/\s*ts_(?:std_dev|stddev|mean)\s*\(\s*returns\s*,\s*(\d+)/);
    if (rsMatch) {
      addEvidence('REVERSAL', 4);
      const lb = parseInt(rsMatch[1]);
      reversalLookback = reversalLookback !== undefined ? Math.min(reversalLookback, lb) : lb;
      hasRetSrc.push(true);
    }

    // ── MOMENTUM ──
    if (/ts_returns\s*\(/.test(lower)
        || /ts_rank\s*\(\s*(?:close|high|low|open|vwap)\s*,/.test(lower)) {
      addEvidence('MOMENTUM', 4);
    }

    // ── QUALITY ──
    const qualityFields = ['cashflow_op', 'roe', 'roic', 'gross_margin', 'accruals', 'operating_income', 'ebitda'];
    for (const f of qualityFields) {
      if (new RegExp(`\\b${f}\\b`).test(lower)) addEvidence('QUALITY', 2);
    }

    // ── VALUE ──
    const valueFields = ['book_to_price', 'pe_ratio', 'pb_ratio', 'earnings_yield', 'cashflow_yield', 'dividend_yield'];
    for (const f of valueFields) {
      if (new RegExp(`\\b${f}\\b`).test(lower)) addEvidence('VALUE', 2);
    }

    // ── VOLATILITY ──
    if (/ts_(?:std_dev|stddev|kurtosis|skewness)\s*\(/.test(lower)) {
      addEvidence('VOLATILITY', 3);
    }

    // ── LIQUIDITY ──
    if (/\b(?:volume|adv20|turnover)\b/.test(lower)) {
      addEvidence('LIQUIDITY', 2);
    }

    // ── SIZE ──
    // Only detect cap/ln_cap/market_cap as standalone (not as ratio denominator)
    const ratiosWithCap = /\b(?:cashflow_op|book_to_price|pe_ratio|pb_ratio|earnings)\s*\/\s*(?:ln_cap|market_cap|\bcap\b)/.test(lower);
    if (!ratiosWithCap) {
      if (/\b(?:ln_cap|market_cap)\b/.test(lower) || /\bcap\b/.test(lower)) {
        addEvidence('SIZE', 2);
      }
    }

    // Determine reversal source
    if (reversalLookback !== undefined) {
      if (hasCloseSrc.length > 0 && hasRetSrc.length > 0) {
        reversalSource = 'mixed';
      } else if (hasCloseSrc.length > 0) {
        reversalSource = 'close';
      } else if (hasRetSrc.length > 0) {
        reversalSource = 'returns';
      }
    }

    return { scores, reversalLookback, reversalSource };
  }

  /**
   * Classify archetype from factor evidence totals.
   * Dominant factor must have >= 50% of total evidence to be the archetype;
   * otherwise returns MIXED.
   */
  private classifyArchetype(factorTotals: Map<string, number>, reversalLookback?: number): AlphaArchetype {
    if (factorTotals.size === 0) return 'MIXED';

    const total = [...factorTotals.values()].reduce((s, v) => s + v, 0);
    if (total === 0) return 'MIXED';

    const sorted = [...factorTotals.entries()].sort((a, b) => b[1] - a[1]);
    const [topFactor, topScore] = sorted[0];

    if (topScore / total >= 0.5) {
      if (topFactor === 'REVERSAL') {
        if (!reversalLookback || reversalLookback <= 30) return 'SHORT_TERM_REVERSAL';
        if (reversalLookback <= 60) return 'MEDIUM_TERM_REVERSAL';
        return 'LONG_TERM_REVERSAL';
      }
      const map: Record<string, AlphaArchetype> = {
        MOMENTUM: 'MOMENTUM', VALUE: 'VALUE', QUALITY: 'QUALITY',
        VOLATILITY: 'VOLATILITY', LIQUIDITY: 'LIQUIDITY', SIZE: 'SIZE',
      };
      return map[topFactor] || 'MIXED';
    }

    return 'MIXED';
  }

  /**
   * Full factor profile classification: extract components → compute evidence →
   * determine archetype → build exposure vector → return FactorProfile.
   */
  classifyIntoFactorProfile(expression: string): FactorProfile {
    const components = this.extractSignalComponents(expression);
    const factorTotals = new Map<string, number>();
    const compResults: Array<{
      scores: Map<string, number>;
      reversalLookback?: number;
      reversalSource?: ReversalSource;
    }> = [];

    for (const comp of components) {
      const result = this.classifyComponent(comp);
      compResults.push(result);
      for (const [factor, score] of result.scores) {
        factorTotals.set(factor, (factorTotals.get(factor) || 0) + score);
      }
    }

    // Find the component with the strongest reversal evidence
    let reversalLookback: number | undefined;
    let reversalSource: ReversalSource | undefined;
    let maxRevScore = 0;
    for (const r of compResults) {
      const revScore = r.scores.get('REVERSAL') || 0;
      if (revScore > maxRevScore && r.reversalLookback !== undefined) {
        maxRevScore = revScore;
        reversalLookback = r.reversalLookback;
        reversalSource = r.reversalSource;
      }
    }

    const archetype = this.classifyArchetype(factorTotals, reversalLookback);
    const totalEv = [...factorTotals.values()].reduce((s, v) => s + v, 0);

    if (totalEv === 0) {
      return {
        archetype: 'MIXED', exposures: [],
        dominantFamily: 'OTHER', dominantStrength: 0,
      };
    }

    const exposures: FactorExposure[] = [];
    for (const [factor, score] of factorTotals) {
      const strength = score / totalEv;
      let subFamily: string | undefined;
      if (factor === 'REVERSAL' && reversalLookback !== undefined) {
        subFamily = reversalLookback <= 30 ? 'SHORT_TERM'
                  : reversalLookback <= 60 ? 'MEDIUM_TERM'
                  : 'LONG_TERM';
      }
      exposures.push({ parentFamily: factor, subFamily, strength });
    }

    exposures.sort((a, b) => b.strength - a.strength);
    const dominant = exposures[0];

    return {
      archetype,
      exposures,
      dominantFamily: dominant?.parentFamily || 'OTHER',
      dominantStrength: dominant?.strength || 0,
      reversalSignature: reversalLookback !== undefined
        ? { lookback: reversalLookback, source: reversalSource || 'close' }
        : undefined,
    };
  }

  /**
   * Compute exposure overlap between two factor profiles.
   * At 'parent' level: aggregate sub-families into parent families.
   * At 'child' level: use full granularity (parent.subFamily keys).
   */
  private computeExposureOverlap(
    a: FactorExposure[],
    b: FactorExposure[],
    level: 'parent' | 'child'
  ): number {
    const toKey = (e: FactorExposure): string =>
      level === 'child' && e.subFamily
        ? `${e.parentFamily}.${e.subFamily}`
        : e.parentFamily;

    const mapA = new Map<string, number>();
    const mapB = new Map<string, number>();

    for (const e of a) mapA.set(toKey(e), (mapA.get(toKey(e)) || 0) + e.strength);
    for (const e of b) mapB.set(toKey(e), (mapB.get(toKey(e)) || 0) + e.strength);

    const allKeys = new Set([...mapA.keys(), ...mapB.keys()]);
    let num = 0, den = 0;
    for (const key of allKeys) {
      const va = mapA.get(key) || 0;
      const vb = mapB.get(key) || 0;
      num += Math.min(va, vb);
      den += Math.max(va, vb);
    }
    return den > 0 ? num / den : 0;
  }

  /**
   * Build a rejection result from the factor-profile gate.
   * Records the rejection in the archetype feedback queue for LLM prompts.
   */
  private buildFactorRejection(
    candidate: AlphaCandidate,
    cProfile: FactorProfile,
    fp: AlphaFingerprint,
    sProfile: FactorProfile,
    condition: string,
    reason: string,
    clusterId: string,
    similarity: number
  ): {
    accepted: false;
    averageSimilarity: number;
    topMatches: Array<{ clusterId: string; similarity: number }>;
    rejectionReason: string;
  } {
    const cExposures = cProfile.exposures
      .map(e => `${e.parentFamily}${e.subFamily ? '.' + e.subFamily : ''}=${(e.strength * 100).toFixed(0)}%`)
      .join(', ');
    const sExposures = sProfile.exposures
      .map(e => `${e.parentFamily}${e.subFamily ? '.' + e.subFamily : ''}=${(e.strength * 100).toFixed(0)}%`)
      .join(', ');

    const rejectionReason =
`[${condition}] ${reason}

Candidate: ${cProfile.archetype} (dominant: ${cProfile.dominantFamily} @ ${(cProfile.dominantStrength * 100).toFixed(0)}%)
  exposures: ${cExposures}

Submitted (${clusterId}): ${sProfile.archetype} (dominant: ${sProfile.dominantFamily} @ ${(sProfile.dominantStrength * 100).toFixed(0)}%)
  exposures: ${sExposures}

Rejected pre-simulation: same economic factor cluster detected.`;

    // Record in archetype feedback queue
    this.archetypeFeedbackQueue.push({
      archetype: cProfile.archetype,
      dominantFamily: cProfile.dominantFamily,
      dominantStrength: cProfile.dominantStrength,
      exposureSummary: cExposures,
      condition,
      reversalInfo: cProfile.reversalSignature
        ? `lb=${cProfile.reversalSignature.lookback}, src=${cProfile.reversalSignature.source}`
        : '',
      timestamp: Date.now(),
    });
    if (this.archetypeFeedbackQueue.length > 10) {
      this.archetypeFeedbackQueue.shift();
    }

    // Also pipe to legacy queue for backward compat
    this.recordCorrelationRejection(candidate, {
      pcaCoverage: similarity,
      topMatches: [{ clusterId, similarity }],
    }, {
      fields: cProfile.exposures.map(e => e.parentFamily),
      operators: [condition, cProfile.archetype],
    });

    return {
      accepted: false,
      averageSimilarity: similarity,
      topMatches: [{ clusterId, similarity }],
      rejectionReason,
    };
  }

  /**
   * Return a compact summary of the most recent factor-profile rejections
   * for injection into LLM prompts.
   */
  getArchetypeSummary(): string {
    if (this.archetypeFeedbackQueue.length === 0
        && this.correlationFeedbackQueue.length === 0) return '';

    const lines: string[] = [];
    const recent = this.archetypeFeedbackQueue.slice(-3);
    for (const r of recent) {
      const revInfo = r.reversalInfo ? ` [${r.reversalInfo}]` : '';
      lines.push(
        `- REJECTED: ${r.archetype}${revInfo} (strength ${(r.dominantStrength * 100).toFixed(0)}%)`
        + ` — exposures: ${r.exposureSummary}`
      );
    }

    // If no archetype rejections yet, fall back to legacy queue
    if (lines.length === 0) {
      const legacy = this.correlationFeedbackQueue.slice(-3);
      for (const r of legacy) {
        const fields = [...new Set(r.fields || [])].slice(0, 3).join(', ');
        lines.push(`- REJECTED: pattern using fields [${fields || 'none'}] — similarity ${(r.similarity * 100).toFixed(0)}%`);
      }
    }

    const archetypeCounts = this.computeArchetypeCounts();
    const topArch = [...archetypeCounts.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 4)
      .map(([a, c]) => `${a} (${c})`)
      .join(', ');

    return [
      '',
      '## Recent Factor Rejections:',
      ...lines,
      '',
      topArch ? `Current portfolio archetype distribution: ${topArch}` : '',
      'Try a different factor family to increase portfolio diversity.',
    ].filter(Boolean).join('\n') || '';
  }

  /** Count how many fingerprints belong to each archetype */
  private computeArchetypeCounts(): Map<string, number> {
    const counts = new Map<string, number>();
    for (const fp of this.fingerprints.values()) {
      if (fp.factorProfile) {
        const arch = fp.factorProfile.archetype;
        counts.set(arch, (counts.get(arch) || 0) + 1);
      }
    }
    return counts;
  }

  hasSubmittedBaseline(): boolean {
    return this.submittedBaselineIds.size > 0;
  }

  // --- Pairwise Correlation Matrix for Living Alphas ---

  computePairwiseCorrelations(alphas: WQAlpha[]): Map<string, Map<string, number>> {
    const matrix = new Map<string, Map<string, number>>();

    for (let i = 0; i < alphas.length; i++) {
      matrix.set(alphas[i].id, new Map());
      for (let j = 0; j < alphas.length; j++) {
        if (i === j) {
          matrix.get(alphas[i].id)!.set(alphas[j].id, 1.0);
        } else {
          // Use sharpe-based correlation as proxy (actual would need return data)
          const corr = Math.abs(alphas[i].sharpe * alphas[j].sharpe) / 
                       (Math.abs(alphas[i].sharpe) + Math.abs(alphas[j].sharpe) + 0.001);
          matrix.get(alphas[i].id)!.set(alphas[j].id, corr);
        }
      }
    }

    return matrix;
  }

  reset(): void {
    this.fingerprints.clear();
    this.alphaReturns.clear();
    this.categoryCounts.clear();
    this.styleCounts.clear();
    this.correlationFeedbackQueue = [];
    this.archetypeFeedbackQueue = [];
    this.wqBaselineAlphaIds.clear();
    this.blacklistedPatternSignatures.clear();
  }
}
