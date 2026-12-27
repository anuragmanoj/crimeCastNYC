use crimecast_core::{mine_rules, MinerConfig, MiningError};

#[test]
fn empty_and_all_empty_transactions_produce_no_rules() {
    let cfg = MinerConfig {
        min_support: 0.25,
        min_confidence: 0.5,
        max_itemset_len: 3,
    };
    assert!(mine_rules(&[], &cfg).expect("empty").is_empty());
    assert!(mine_rules(&[vec![], vec![]], &cfg)
        .expect("all empty")
        .is_empty());
}

#[test]
fn min_support_one_only_keeps_universal_items() {
    let tx = vec![vec![1, 2, 3], vec![1, 2, 4], vec![1, 2, 2]];
    let cfg = MinerConfig {
        min_support: 1.0,
        min_confidence: 1.0,
        max_itemset_len: 3,
    };
    let rules = mine_rules(&tx, &cfg).expect("universal");
    assert_eq!(rules.len(), 2);
    assert_eq!(rules[0].antecedent, vec![1]);
    assert_eq!(rules[0].consequent, 2);
    assert_eq!(rules[0].count, 3);
    assert_eq!(rules[1].antecedent, vec![2]);
    assert_eq!(rules[1].consequent, 1);
    assert_eq!(rules[1].count, 3);
}

#[test]
fn multi_word_bitset_matches_exact_counts_across_150_transactions() {
    let mut tx = Vec::with_capacity(150);
    for i in 0..150 {
        if i < 90 {
            tx.push(vec![10, 20, 30]);
        } else if i < 120 {
            tx.push(vec![10, 20]);
        } else {
            tx.push(vec![30, 40]);
        }
    }
    let cfg = MinerConfig {
        min_support: 0.5,
        min_confidence: 0.7,
        max_itemset_len: 3,
    };
    let rules = mine_rules(&tx, &cfg).expect("multi-word");
    let pair = rules
        .iter()
        .find(|r| r.antecedent == vec![10] && r.consequent == 20)
        .expect("10->20");
    assert_eq!(pair.count, 120);
    assert!((pair.support - 0.8).abs() < 1e-12);
    assert!((pair.confidence - 1.0).abs() < 1e-12);

    let triple = rules
        .iter()
        .find(|r| r.antecedent == vec![10, 20] && r.consequent == 30)
        .expect("10,20->30");
    assert_eq!(triple.count, 90);
    assert!((triple.confidence - 0.75).abs() < 1e-12);

    let trailing = rules
        .iter()
        .find(|r| r.antecedent == vec![30] && r.consequent == 10)
        .expect("30->10");
    assert_eq!(trailing.count, 90);
    assert!((trailing.confidence - 0.75).abs() < 1e-12);
}

#[test]
fn rejects_invalid_miner_configurations() {
    let invalid = [
        MinerConfig {
            min_support: -0.1,
            min_confidence: 0.5,
            max_itemset_len: 3,
        },
        MinerConfig {
            min_support: 1.01,
            min_confidence: 0.5,
            max_itemset_len: 3,
        },
        MinerConfig {
            min_support: f64::NAN,
            min_confidence: 0.5,
            max_itemset_len: 3,
        },
    ];
    for cfg in invalid {
        assert_eq!(mine_rules(&[], &cfg), Err(MiningError::InvalidMinSupport));
    }
    assert_eq!(
        mine_rules(
            &[],
            &MinerConfig {
                min_support: 0.2,
                min_confidence: 1.2,
                max_itemset_len: 3,
            }
        ),
        Err(MiningError::InvalidMinConfidence)
    );
    assert_eq!(
        mine_rules(
            &[],
            &MinerConfig {
                min_support: 0.2,
                min_confidence: 0.5,
                max_itemset_len: 1,
            }
        ),
        Err(MiningError::InvalidMaxItemsetLen)
    );
}
