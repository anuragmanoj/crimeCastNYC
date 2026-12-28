use std::collections::BTreeMap;
use std::fmt;

/// Maximum allowed itemset length to prevent exponential Apriori blowup.
pub const MAX_ITEMSET_LEN: usize = 16;

/// Configuration for bitset Apriori co-occurrence mining.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinerConfig {
    pub min_support: f64,
    pub min_confidence: f64,
    pub max_itemset_len: usize,
}

impl MinerConfig {
    pub fn validate(&self) -> Result<(), MiningError> {
        if !self.min_support.is_finite() || self.min_support <= 0.0 || self.min_support > 1.0 {
            return Err(MiningError::InvalidMinSupport);
        }
        if !self.min_confidence.is_finite() || !(0.0..=1.0).contains(&self.min_confidence) {
            return Err(MiningError::InvalidMinConfidence);
        }
        if self.max_itemset_len < 2 || self.max_itemset_len > MAX_ITEMSET_LEN {
            return Err(MiningError::InvalidMaxItemsetLen);
        }
        Ok(())
    }
}

/// Directed association rule `antecedent -> consequent`.
#[derive(Debug, Clone, PartialEq)]
pub struct AssociationRule {
    pub antecedent: Vec<u16>,
    pub consequent: u16,
    pub support: f64,
    pub confidence: f64,
    pub count: usize,
}

/// Validation errors for rule mining.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MiningError {
    InvalidMinSupport,
    InvalidMinConfidence,
    InvalidMaxItemsetLen,
}

impl fmt::Display for MiningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MiningError::InvalidMinSupport => write!(f, "min_support must be in (0.0, 1.0]"),
            MiningError::InvalidMinConfidence => {
                write!(f, "min_confidence must be in [0.0, 1.0]")
            }
            MiningError::InvalidMaxItemsetLen => {
                write!(f, "max_itemset_len must be in 2..={MAX_ITEMSET_LEN}")
            }
        }
    }
}

impl std::error::Error for MiningError {}

/// Mines exact association rules using vertical `u64` bitset intersections.
/// Empty transactions are skipped. Rules are ordered deterministically by `(antecedent, consequent)`.
pub fn mine_rules(
    transactions: &[Vec<u16>],
    config: &MinerConfig,
) -> Result<Vec<AssociationRule>, MiningError> {
    config.validate()?;

    let non_empty: Vec<Vec<u16>> = transactions
        .iter()
        .filter(|t| !t.is_empty())
        .map(|t| {
            let mut items = t.clone();
            items.sort_unstable();
            items.dedup();
            items
        })
        .collect();

    let n_tx = non_empty.len();
    if n_tx == 0 {
        return Ok(Vec::new());
    }
    let n_words = n_tx.div_ceil(64);
    let mut item_bitsets: BTreeMap<u16, Vec<u64>> = BTreeMap::new();
    for (tx_idx, tx) in non_empty.iter().enumerate() {
        let word = tx_idx / 64;
        let mask = 1u64 << (tx_idx % 64);
        for &item in tx {
            item_bitsets
                .entry(item)
                .or_insert_with(|| vec![0u64; n_words])[word] |= mask;
        }
    }

    let mut all_counts: BTreeMap<Vec<u16>, usize> = BTreeMap::new();
    let mut current_level: BTreeMap<Vec<u16>, (Vec<u64>, usize)> = BTreeMap::new();
    for (item, bits) in item_bitsets {
        let count = bitset_count(&bits);
        if (count as f64 / n_tx as f64) >= config.min_support {
            let key = vec![item];
            all_counts.insert(key.clone(), count);
            current_level.insert(key, (bits, count));
        }
    }

    let mut frequent_sets: Vec<(Vec<u16>, usize)> = Vec::new();
    let mut size = 2usize;
    while size <= config.max_itemset_len && current_level.len() >= 2 {
        let keys: Vec<Vec<u16>> = current_level.keys().cloned().collect();
        let mut next_level: BTreeMap<Vec<u16>, (Vec<u64>, usize)> = BTreeMap::new();

        for i in 0..keys.len() {
            let a = &keys[i];
            for b in keys.iter().skip(i + 1) {
                if a[..size - 2] != b[..size - 2] {
                    break;
                }
                let mut cand = Vec::with_capacity(size);
                cand.extend_from_slice(a);
                cand.push(b[size - 2]);

                if !all_subsets_frequent(&cand, &current_level) {
                    continue;
                }
                let bits_a = &current_level[a].0;
                let bits_b = &current_level[b].0;
                let (inter, count) = bitset_and(bits_a, bits_b);
                if (count as f64 / n_tx as f64) >= config.min_support {
                    all_counts.insert(cand.clone(), count);
                    frequent_sets.push((cand.clone(), count));
                    next_level.insert(cand, (inter, count));
                }
            }
        }
        current_level = next_level;
        size += 1;
    }

    let mut rules = Vec::new();
    for (itemset, item_count) in frequent_sets {
        let support = item_count as f64 / n_tx as f64;
        for idx in 0..itemset.len() {
            let consequent = itemset[idx];
            let mut antecedent = Vec::with_capacity(itemset.len() - 1);
            antecedent.extend_from_slice(&itemset[..idx]);
            antecedent.extend_from_slice(&itemset[idx + 1..]);
            if let Some(&ante_count) = all_counts.get(&antecedent) {
                let confidence = item_count as f64 / ante_count as f64;
                if confidence >= config.min_confidence {
                    rules.push(AssociationRule {
                        antecedent,
                        consequent,
                        support,
                        confidence,
                        count: item_count,
                    });
                }
            }
        }
    }

    rules.sort_by(|a, b| {
        a.antecedent
            .cmp(&b.antecedent)
            .then_with(|| a.consequent.cmp(&b.consequent))
    });
    Ok(rules)
}

fn bitset_count(bits: &[u64]) -> usize {
    bits.iter().map(|w| w.count_ones() as usize).sum()
}

fn bitset_and(a: &[u64], b: &[u64]) -> (Vec<u64>, usize) {
    let mut out = Vec::with_capacity(a.len());
    let mut count = 0usize;
    for (&wa, &wb) in a.iter().zip(b.iter()) {
        let w = wa & wb;
        count += w.count_ones() as usize;
        out.push(w);
    }
    (out, count)
}

fn all_subsets_frequent(
    candidate: &[u16],
    prev_level: &BTreeMap<Vec<u16>, (Vec<u64>, usize)>,
) -> bool {
    let mut subset = Vec::with_capacity(candidate.len() - 1);
    for skip in 0..candidate.len() {
        subset.clear();
        subset.extend_from_slice(&candidate[..skip]);
        subset.extend_from_slice(&candidate[skip + 1..]);
        if !prev_level.contains_key(&subset) {
            return false;
        }
    }
    true
}
