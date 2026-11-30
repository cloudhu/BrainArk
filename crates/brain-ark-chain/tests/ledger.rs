//! 账本的端到端行为与安全属性。
//!
//! 这里测的不是"happy path 能跑通"，而是"哪些事必须被拒绝"。账本的价值几乎全部
//! 在拒绝上：能记账的东西很多，能拒绝伪造的东西很少。

use brain_ark_chain::{
    Account, AuditPolicy, ChainError, ComputeReceipt, Ledger, Transaction, TxBody, Verdict,
    WorkOrder, judge, result_hash,
};

fn account(byte: u8) -> Account {
    // 固定种子而不是随机账户：随机会让失败的断言无法复现。
    Account::from_seed(&[byte; 32])
}

/// 20 000 神经元 × 100 tick = 2 000 000 neuron-ticks = 2 个奖励单位。
fn order() -> WorkOrder {
    WorkOrder {
        config_digest: 7,
        tick_start: 0,
        tick_end: 100,
        neuron_total: 20_000,
        share: None,
    }
}

fn sample_result() -> [u8; 32] {
    result_hash([(0_u64, 1_u64), (1, 2), (2, 5)])
}

/// 给某个账户铸一笔奖励，返回已应用的账本。
fn fund(mut ledger: Ledger, issuer: &Account, worker: &Account, nonce: u64) -> Ledger {
    let receipt = ComputeReceipt::sign(worker, order(), sample_result(), 3, 3, 12);
    let receipt_hash = receipt.hash();
    let reward = order().reward_units().expect("工作量合法");
    ledger
        .register_receipt(receipt_hash, reward)
        .expect("登记凭证");
    let tx = Transaction::sign(
        issuer,
        nonce,
        TxBody::Payout {
            receipt_hash,
            to: worker.id(),
            amount: reward,
        },
    );
    let block = ledger.propose(vec![tx], 0, issuer).expect("构造区块");
    ledger.apply(&block).expect("应用区块");
    ledger
}

#[test]
fn receipt_pays_exactly_once() {
    let issuer = account(1);
    let alice = account(2);
    let ledger = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);

    assert_eq!(ledger.account(alice.id()).balance, 2);
    assert_eq!(ledger.total_supply(), 2);

    // 同一份凭证再领一次：账本必须在出块预演阶段就拒绝。
    let receipt = ComputeReceipt::sign(&alice, order(), sample_result(), 3, 3, 12);
    let again = Transaction::sign(
        &issuer,
        1,
        TxBody::Payout {
            receipt_hash: receipt.hash(),
            to: alice.id(),
            amount: 2,
        },
    );
    let error = ledger
        .propose(vec![again], 1, &issuer)
        .expect_err("不得重复发放");
    assert_eq!(error, ChainError::UnknownReceipt);
}

#[test]
fn payout_amount_cannot_be_self_asserted() {
    let issuer = account(1);
    let alice = account(2);
    let receipt = ComputeReceipt::sign(&alice, order(), sample_result(), 3, 3, 12);
    let receipt_hash = receipt.hash();

    let mut ledger = Ledger::new(issuer.id());
    ledger.register_receipt(receipt_hash, 2).expect("登记凭证");

    // 发行方试图多发：金额必须与凭证折算结果对上。
    let inflated = Transaction::sign(
        &issuer,
        0,
        TxBody::Payout {
            receipt_hash,
            to: alice.id(),
            amount: 1_000,
        },
    );
    let error = ledger
        .propose(vec![inflated], 0, &issuer)
        .expect_err("金额不得自填");
    assert_eq!(
        error,
        ChainError::RewardMismatch {
            expected: 2,
            got: 1_000
        }
    );
}

#[test]
fn double_spend_is_rejected() {
    let issuer = account(1);
    let alice = account(2);
    let bob = account(3);
    let carol = account(4);
    let mut ledger = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);

    let first = Transaction::sign(
        &alice,
        0,
        TxBody::Transfer {
            to: bob.id(),
            amount: 2,
        },
    );
    let block = ledger.propose(vec![first], 1, &issuer).expect("第一笔合法");
    ledger.apply(&block).expect("应用第一笔");

    let second = Transaction::sign(
        &alice,
        1,
        TxBody::Transfer {
            to: carol.id(),
            amount: 2,
        },
    );
    let error = ledger
        .propose(vec![second], 2, &issuer)
        .expect_err("余额已空");
    assert_eq!(
        error,
        ChainError::InsufficientFunds {
            available: 0,
            needed: 2
        }
    );
}

#[test]
fn replayed_transaction_is_rejected() {
    let issuer = account(1);
    let alice = account(2);
    let bob = account(3);
    let mut ledger = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);

    let tx = Transaction::sign(
        &alice,
        0,
        TxBody::Transfer {
            to: bob.id(),
            amount: 1,
        },
    );
    let block = ledger
        .propose(vec![tx.clone()], 1, &issuer)
        .expect("首笔合法");
    ledger.apply(&block).expect("应用首笔");

    // 原样重放：nonce 已经前进到 1，必须拒绝。
    let error = ledger
        .propose(vec![tx], 2, &issuer)
        .expect_err("重放必须失败");
    assert_eq!(
        error,
        ChainError::BadNonce {
            expected: 1,
            got: 0
        }
    );
}

#[test]
fn tampered_header_breaks_signature() {
    let issuer = account(1);
    let alice = account(2);
    let ledger = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);
    let block = ledger.propose(Vec::new(), 1, &issuer).expect("空块合法");

    let mut tampered = block;
    tampered.header.timestamp_ms = 999;
    assert_eq!(tampered.header.verify(), Err(ChainError::BadSignature));
}

#[test]
fn unsigned_block_is_rejected() {
    let issuer = account(1);
    let alice = account(2);
    let mut ledger = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);

    let mut block = ledger.propose(Vec::new(), 1, &issuer).expect("空块合法");
    block.header.signature = [0; 64];
    assert_eq!(ledger.apply(&block), Err(ChainError::BadSignature));
}

#[test]
fn only_issuer_can_produce_blocks() {
    let issuer = account(1);
    let impostor = account(9);
    let ledger = Ledger::new(issuer.id());
    let error = ledger
        .propose(Vec::new(), 0, &impostor)
        .expect_err("冒充发行方必须失败");
    assert_eq!(error, ChainError::NotIssuer);
}

#[test]
fn state_root_mismatch_is_rejected() {
    let issuer = account(1);
    let alice = account(2);
    let mut ledger = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);

    let mut block = ledger.propose(Vec::new(), 1, &issuer).expect("空块合法");
    block.header.state_root = [9; 32];
    // 重新签名，让签名重新有效——否则拦下它的是签名检查，测不到状态根这一层。
    block.sign(&issuer).expect("重新签名");
    assert_eq!(ledger.apply(&block), Err(ChainError::BadStateRoot));
}

#[test]
fn replay_is_deterministic() {
    let issuer = account(1);
    let alice = account(2);
    let first = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);
    let second = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);
    assert_eq!(first.state_root(), second.state_root());
    assert_eq!(first.height(), second.height());
}

#[test]
fn staked_funds_cannot_be_transferred() {
    let issuer = account(1);
    let alice = account(2);
    let bob = account(3);
    let mut ledger = fund(Ledger::new(issuer.id()), &issuer, &alice, 0);

    let stake = Transaction::sign(&alice, 0, TxBody::Stake { amount: 2 });
    let block = ledger.propose(vec![stake], 1, &issuer).expect("质押合法");
    ledger.apply(&block).expect("应用质押");
    assert_eq!(ledger.account(alice.id()).balance, 0);
    assert_eq!(ledger.account(alice.id()).staked, 2);

    let spend = Transaction::sign(
        &alice,
        1,
        TxBody::Transfer {
            to: bob.id(),
            amount: 1,
        },
    );
    let error = ledger
        .propose(vec![spend], 2, &issuer)
        .expect_err("质押金不可动用");
    assert_eq!(
        error,
        ChainError::InsufficientFunds {
            available: 0,
            needed: 1
        }
    );
}

#[test]
fn audit_catches_a_forged_result() {
    let honest = sample_result();
    let forged = result_hash([(0_u64, 9_u64)]);
    assert_eq!(judge(&honest, &honest), Verdict::Verified);
    assert_eq!(judge(&honest, &forged), Verdict::Faulted);
}

#[test]
fn emission_ceiling_holds_after_many_payouts() {
    let issuer = account(1);
    let mut ledger = Ledger::new(issuer.id());
    let reward = order().reward_units().expect("工作量合法");

    for index in 0..16_u64 {
        let worker = account(u8::try_from(index + 10).expect("测试内取值安全"));
        // 每份凭证的发放序列略有不同，避免凭证哈希撞在一起。
        let hash = result_hash([(index, index + 1)]);
        let receipt = ComputeReceipt::sign(&worker, order(), hash, 1, 1, 1);
        ledger
            .register_receipt(receipt.hash(), reward)
            .expect("登记凭证");
        let tx = Transaction::sign(
            &issuer,
            index,
            TxBody::Payout {
                receipt_hash: receipt.hash(),
                to: worker.id(),
                amount: reward,
            },
        );
        let block = ledger.propose(vec![tx], index, &issuer).expect("构造区块");
        ledger.apply(&block).expect("应用区块");
    }

    assert_eq!(ledger.total_supply(), reward * 16);
    assert!(u128::from(ledger.total_supply()) <= brain_ark_chain::emitted_until(ledger.height()));
}

#[test]
fn policy_must_make_cheating_unprofitable() {
    let weak = AuditPolicy {
        sample_percent: 5,
        penalty_multiple: 2,
    };
    let strong = AuditPolicy {
        sample_percent: 20,
        penalty_multiple: 10,
    };
    assert!(!weak.cheating_unprofitable());
    assert!(strong.cheating_unprofitable());
    assert!(strong.validate().is_ok());
}
