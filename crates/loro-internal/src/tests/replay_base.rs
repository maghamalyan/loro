//! Replay-base selection: the bounded multi-head critical version search
//! (`OpLog::latest_critical_version_below_meet`) and its wiring in
//! `iter_from_replay_base_causally`.
//!
//! The DAG shape under test is the criss-cross that continuous two-peer sync
//! produces: every merge point has two heads, so the single-head descent
//! (`latest_single_head_critical_version`) stays stuck at the initial fork
//! point while the multi-head fixpoint finds the last fully synced version.

use crate::dag::DagUtils;
use crate::diff_calc::DiffMode;
use crate::loro::ExportMode;
use crate::oplog::CriticalVersionSearch;
use crate::{LoroDoc, VersionVector};

fn exchange(a: &LoroDoc, b: &LoroDoc) {
    let ua = a.export(ExportMode::updates(&b.oplog_vv())).unwrap();
    let ub = b.export(ExportMode::updates(&a.oplog_vv())).unwrap();
    a.import(&ub).unwrap();
    b.import(&ua).unwrap();
}

/// Two peers that edit concurrently and fully sync after every round.
fn criss_cross(rounds: usize) -> (LoroDoc, LoroDoc) {
    let a = LoroDoc::new_auto_commit();
    a.set_peer_id(1).unwrap();
    a.get_text("t").insert_unicode(0, "base").unwrap();
    a.commit_then_renew();
    let b = a.fork();
    b.set_peer_id(2).unwrap();
    for _ in 0..rounds {
        a.get_text("t").insert_unicode(0, "a").unwrap();
        a.commit_then_renew();
        b.get_text("t").insert_unicode(0, "b").unwrap();
        b.commit_then_renew();
        exchange(&a, &b);
    }
    (a, b)
}

/// One more unsynced concurrent pair on top of a synced criss-cross, with
/// `b`'s side imported into `a`. Returns `(a, sync_vv, before, after)`.
fn one_concurrent_import(rounds: usize) -> (LoroDoc, VersionVector, VersionVector, VersionVector) {
    let (a, b) = criss_cross(rounds);
    let sync_vv = a.oplog_vv();
    assert_eq!(sync_vv, b.oplog_vv());

    a.get_text("t").insert_unicode(0, "a").unwrap();
    a.commit_then_renew();
    b.get_text("t").insert_unicode(0, "b").unwrap();
    b.commit_then_renew();

    let before = a.oplog_vv();
    let update = b.export(ExportMode::updates(&before)).unwrap();
    a.import(&update).unwrap();
    let after = a.oplog_vv();
    (a, sync_vv, before, after)
}

/// Randomized multi-peer edit/sync workload: on ordinary concurrent
/// histories the search must always find a critical base — never fall back
/// to the single-head descent. (An earlier rounds-style cap on the fixpoint
/// caused a silent fallback on roughly a third of such imports.)
#[test]
fn randomized_sync_never_exhausts_the_search_budget() {
    use crate::oplog::CRITICAL_BASE_FALLBACK_COUNT;

    struct Lcg(u64);
    impl Lcg {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % n
        }
    }
    let mut rng = Lcg(0xC0FFEE);

    let docs: Vec<LoroDoc> = (1..=3)
        .map(|p| {
            let d = LoroDoc::new_auto_commit();
            d.set_peer_id(p).unwrap();
            d
        })
        .collect();
    docs[0].get_text("t").insert_unicode(0, "seed").unwrap();
    docs[0].commit_then_renew();
    let all = docs[0].export(ExportMode::all_updates()).unwrap();
    docs[1].import(&all).unwrap();
    docs[2].import(&all).unwrap();

    let fallbacks_before = CRITICAL_BASE_FALLBACK_COUNT.with(|c| c.get());
    let rebuilds_before = crate::diff_calc::FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
    for _ in 0..600 {
        let i = rng.below(3);
        if rng.below(3) == 0 {
            let j = (i + 1 + rng.below(2)) % 3;
            let u = docs[i]
                .export(ExportMode::updates(&docs[j].oplog_vv()))
                .unwrap();
            docs[j].import(&u).unwrap();
        } else {
            let t = docs[i].get_text("t");
            let pos = rng.below(t.len_unicode() + 1);
            t.insert_unicode(pos, "x").unwrap();
            docs[i].commit_then_renew();
        }
    }
    for _ in 0..2 {
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    let u = docs[i]
                        .export(ExportMode::updates(&docs[j].oplog_vv()))
                        .unwrap();
                    docs[j].import(&u).unwrap();
                }
            }
        }
    }
    assert_eq!(
        docs[0].get_text("t").to_string(),
        docs[1].get_text("t").to_string()
    );
    assert_eq!(
        docs[0].get_text("t").to_string(),
        docs[2].get_text("t").to_string()
    );
    let fallbacks = CRITICAL_BASE_FALLBACK_COUNT.with(|c| c.get()) - fallbacks_before;
    assert_eq!(
        fallbacks, 0,
        "the bounded search fell back to the single-head descent"
    );
    let rebuilds = crate::diff_calc::FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) - rebuilds_before;
    assert_eq!(
        rebuilds, 0,
        "randomized concurrent imports must not rebuild the tracker"
    );
}

#[test]
fn multi_head_critical_base_on_criss_cross_sync() {
    let (a, sync_vv, before, after) = one_concurrent_import(4);
    let before_frontiers = a.oplog().lock().dag.vv_to_frontiers(&before);
    let after_frontiers = a.oplog_frontiers();

    let oplog = a.oplog().lock();
    // On this DAG shape every synced version has two heads, so the single-head
    // descent stays stuck at the initial fork point (before peer 2's first op)
    // no matter how many rounds have passed…
    let single_head = oplog
        .dag
        .latest_single_head_critical_version(&before_frontiers, &after_frontiers);
    let single_head_vv = oplog.dag.frontiers_to_vv(&single_head).unwrap();
    assert!(!single_head_vv.includes_id(loro_common::ID::new(2, 0)));
    // …while the multi-head search retreats only to the last synced version.
    let (base, _) =
        oplog.iter_from_replay_base_causally(&before, &before_frontiers, &after, &after_frontiers);
    assert_eq!(base.vv, sync_vv);
    assert!(base.is_critical);
    assert_eq!(base.diff_mode, DiffMode::Import);
}

#[test]
fn fixpoint_returns_the_greatest_cut() {
    let (a, sync_vv, before, after) = one_concurrent_import(3);
    let mut merged = before.clone();
    merged.merge(&after);

    let oplog = a.oplog().lock();
    let res = oplog.latest_critical_version_below_meet(&before, &after, &merged);
    assert_eq!(res, CriticalVersionSearch::Found(sync_vv));
}

#[test]
fn disjoint_histories_have_no_cut_below_the_meet() {
    let a = LoroDoc::new_auto_commit();
    a.set_peer_id(1).unwrap();
    a.get_text("t").insert_unicode(0, "aaa").unwrap();
    a.commit_then_renew();
    let b = LoroDoc::new_auto_commit();
    b.set_peer_id(2).unwrap();
    b.get_text("t").insert_unicode(0, "bbb").unwrap();
    b.commit_then_renew();

    let before = a.oplog_vv();
    let before_frontiers = a.oplog_frontiers();
    a.import(&b.export(ExportMode::all_updates()).unwrap())
        .unwrap();
    let after = a.oplog_vv();
    let after_frontiers = a.oplog_frontiers();

    let oplog = a.oplog().lock();
    let mut merged = before.clone();
    merged.merge(&after);
    assert_eq!(
        oplog.latest_critical_version_below_meet(&before, &after, &merged),
        CriticalVersionSearch::NoneBelowMeet
    );
    // ∅ is trivially critical; the wiring reports it as such.
    let (base, _) =
        oplog.iter_from_replay_base_causally(&before, &before_frontiers, &after, &after_frontiers);
    assert!(base.vv.is_empty());
    assert!(base.is_critical);
}

// ---- Trusting a critical replay base (richtext) ----

/// peer 1 commits `insert + mark` in ONE change, so `StyleStart` and
/// `StyleEnd` are adjacent counters inside a single change. Peers 2 and 3
/// then fork *between* those two counters (detached editing on a mid-change
/// frontier), which is the only way a doc version can sit inside a style
/// pair. The greatest critical cut then lands between the two ops of one
/// mark, exercising the unpaired-end recovery path
/// (`style_for_end_anchor`) of the non-rebuilt tracker.
fn style_straddle_forks() -> (LoroDoc, LoroDoc, LoroDoc) {
    use crate::cursor::PosType;
    use crate::version::Frontiers;
    use loro_common::ID;

    let doc1 = LoroDoc::new_auto_commit();
    doc1.set_peer_id(1).unwrap();
    doc1.get_text("r")
        .insert(0, "hello world", PosType::Unicode)
        .unwrap();
    doc1.get_text("r")
        .mark(0, 5, "bold", true.into(), PosType::Unicode)
        .unwrap();
    doc1.commit_then_renew();
    let snapshot = doc1.export(ExportMode::Snapshot).unwrap();

    let mut forks = Vec::new();
    for (peer, s) in [(2u64, "AAA"), (3u64, "BBB")] {
        let d = LoroDoc::new_auto_commit();
        d.set_detached_editing(true);
        d.import(&snapshot).unwrap();
        d.set_peer_id(peer).unwrap();
        d.get_text("t");
        d.get_list("l");
        // Mid-change frontier: after StyleStart (counter 11), before
        // StyleEnd (counter 12).
        d.checkout(&Frontiers::from(ID::new(1, 11))).unwrap();
        d.set_peer_id(peer).unwrap();
        d.get_text("t");
        d.get_list("l");
        d.get_text("r").insert(2, s, PosType::Unicode).unwrap();
        d.commit_then_renew();
        forks.push(d);
    }

    let doc3 = forks.pop().unwrap();
    let doc2 = forks.pop().unwrap();
    (doc1, doc2, doc3)
}

#[test]
fn critical_base_may_cut_between_style_start_and_end() {
    let (doc1, doc2, doc3) = style_straddle_forks();
    let target = LoroDoc::new_auto_commit();
    target
        .import(&doc1.export(ExportMode::Snapshot).unwrap())
        .unwrap();
    target
        .import(
            &doc2
                .export(ExportMode::updates(&target.oplog_vv()))
                .unwrap(),
        )
        .unwrap();

    let before = target.oplog_vv();
    let before_frontiers = target.oplog_frontiers();
    target
        .import(
            &doc3
                .export(ExportMode::updates(&target.oplog_vv()))
                .unwrap(),
        )
        .unwrap();
    let after = target.oplog_vv();
    let after_frontiers = target.oplog_frontiers();

    let oplog = target.oplog().lock();
    let (base, _) =
        oplog.iter_from_replay_base_causally(&before, &before_frontiers, &after, &after_frontiers);
    // A later change to the base search that rounds cuts to change (or style
    // pair) boundaries would silently drop this coverage — keep it pinned.
    assert_eq!(
        base.vv.get(&1).copied(),
        Some(12),
        "base must cut between StyleStart(11) and StyleEnd(12); got {:?}",
        base.vv
    );
    assert!(
        base.is_critical,
        "the mid-mark cut must be reported critical"
    );
    assert_ne!(base.vv, before, "must be a conservative base");
}

#[test]
fn style_straddling_base_converges_in_every_import_order() {
    use crate::diff_calc::FULL_TRACKER_REBUILD_COUNT;
    use crate::version::Frontiers;

    let (doc1, doc2, doc3) = style_straddle_forks();
    let rebuilds_before = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
    // a: import 2 then 3. b: import 3 then 2. c: everything in one batch.
    let a = LoroDoc::new_auto_commit();
    a.import(&doc1.export(ExportMode::Snapshot).unwrap())
        .unwrap();
    a.import(&doc2.export(ExportMode::updates(&a.oplog_vv())).unwrap())
        .unwrap();
    a.import(&doc3.export(ExportMode::updates(&a.oplog_vv())).unwrap())
        .unwrap();

    let b = LoroDoc::new_auto_commit();
    b.import(&doc1.export(ExportMode::Snapshot).unwrap())
        .unwrap();
    b.import(&doc3.export(ExportMode::updates(&b.oplog_vv())).unwrap())
        .unwrap();
    b.import(&doc2.export(ExportMode::updates(&b.oplog_vv())).unwrap())
        .unwrap();

    let rebuilds = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) - rebuilds_before;
    assert_eq!(
        rebuilds, 0,
        "the straddle imports must take the trusted path"
    );

    let c = LoroDoc::new_auto_commit();
    c.import(&doc1.export(ExportMode::Snapshot).unwrap())
        .unwrap();
    let all = vec![
        doc2.export(ExportMode::updates(&c.oplog_vv())).unwrap(),
        doc3.export(ExportMode::updates(&c.oplog_vv())).unwrap(),
    ];
    c.import_batch(&all).unwrap();

    assert_eq!(a.get_text("r").to_string(), b.get_text("r").to_string());
    assert_eq!(a.get_text("r").to_string(), c.get_text("r").to_string());
    assert_eq!(
        a.get_text("r").get_richtext_value(),
        b.get_text("r").get_richtext_value()
    );
    assert_eq!(
        a.get_text("r").get_richtext_value(),
        c.get_text("r").get_richtext_value()
    );

    // Independent oracle: a checkout round-trip through the empty frontiers
    // forces a full-history rebuild, so the trusted incremental result is
    // compared against the rebuild path — not just against itself.
    let incremental = a.get_text("r").get_richtext_value();
    let head = a.oplog_frontiers();
    let oracle_before = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
    a.checkout(&Frontiers::default()).unwrap();
    a.checkout(&head).unwrap();
    assert!(
        FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) > oracle_before,
        "the oracle round-trip must take the rebuild path"
    );
    assert_eq!(a.get_text("r").get_richtext_value(), incremental);
}

/// Continuous two-peer sync with marks: text and styles converge, and the
/// full-history tracker rebuild never fires — every concurrent import is
/// served from a tracker seeded at the (multi-head critical) replay base.
#[test]
fn criss_cross_sync_never_rebuilds_the_text_tracker() {
    use crate::cursor::PosType;
    use crate::diff_calc::FULL_TRACKER_REBUILD_COUNT;

    let a = LoroDoc::new_auto_commit();
    a.set_peer_id(1).unwrap();
    let b = LoroDoc::new_auto_commit();
    b.set_peer_id(2).unwrap();
    a.get_text("r")
        .insert(0, "seed text here", PosType::Unicode)
        .unwrap();
    a.commit_then_renew();
    b.import(&a.export(ExportMode::updates(&b.oplog_vv())).unwrap())
        .unwrap();

    let rebuilds_before = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
    for round in 0..40 {
        for (d, s) in [(&a, "x"), (&b, "y")] {
            let t = d.get_text("r");
            t.insert(1, s, PosType::Unicode).unwrap();
            let len = t.len_unicode();
            t.mark(
                0,
                (len / 2).max(1),
                "bold",
                (round % 2 == 0).into(),
                PosType::Unicode,
            )
            .unwrap();
            d.commit_then_renew();
        }
        exchange(&a, &b);
    }
    assert_eq!(a.get_text("r").to_string(), b.get_text("r").to_string());
    assert_eq!(
        a.get_text("r").get_richtext_value(),
        b.get_text("r").get_richtext_value()
    );
    let rebuilds = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) - rebuilds_before;
    assert_eq!(
        rebuilds, 0,
        "concurrent imports must not rebuild the tracker"
    );

    // Independent oracle: force one rebuild via a checkout round-trip and
    // compare it against the incrementally maintained state.
    let incremental = a.get_text("r").get_richtext_value();
    let head = a.oplog_frontiers();
    a.checkout(&crate::version::Frontiers::default()).unwrap();
    a.checkout(&head).unwrap();
    assert!(
        FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) > rebuilds_before,
        "the oracle round-trip must take the rebuild path"
    );
    assert_eq!(a.get_text("r").get_richtext_value(), incremental);
}

/// A persisted calculator replays ops the tracker has already applied
/// whenever the replay base sits below the version the tracker reached on
/// an earlier round (the shape `LoroDoc::checkout` produces — driven here
/// directly through one persisted `DiffCalculator`). The tracker skips
/// them (`skip_applied`), and the style table must not grow a duplicate
/// entry per re-replayed StyleStart: trusting the base turns what was a
/// once-per-retreat re-replay into one on every step.
#[test]
fn persisted_walks_do_not_duplicate_style_entries() {
    use crate::cursor::PosType;
    use crate::diff_calc::{ContainerDiffCalculator, DiffCalculator, FULL_TRACKER_REBUILD_COUNT};
    use crate::handler::HandlerTrait;

    let a = LoroDoc::new_auto_commit();
    a.set_peer_id(1).unwrap();
    a.get_text("t")
        .insert(0, "seed text", PosType::Unicode)
        .unwrap();
    a.commit_then_renew();
    let b = a.fork();
    b.set_peer_id(2).unwrap();

    // A forward checkout path through half-synced frontiers: `{A_i}` is not
    // critical (B_i is concurrent), so the step to `{A_i, B_i}` replays from
    // the previous sync point and re-applies A_i's ops.
    let rounds = 6;
    let mut stops = vec![a.oplog_frontiers()];
    for round in 0..rounds {
        for (d, s) in [(&a, "x"), (&b, "y")] {
            let t = d.get_text("t");
            t.insert(0, s, PosType::Unicode).unwrap();
            t.mark(0, 4, "bold", (round % 2 == 0).into(), PosType::Unicode)
                .unwrap();
            d.commit_then_renew();
        }
        stops.push(a.oplog_frontiers());
        exchange(&a, &b);
        stops.push(a.oplog_frontiers());
    }

    let oplog = a.oplog().lock();
    let idx = a.get_text("t").idx();
    let mut calc = DiffCalculator::new(true);
    let rebuilds_before = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
    for w in stops.windows(2) {
        let before = oplog.dag.frontiers_to_vv(&w[0]).unwrap();
        let after = oplog.dag.frontiers_to_vv(&w[1]).unwrap();
        calc.calc_diff_internal(&oplog, &before, &w[0], &after, &w[1], None);
    }
    assert_eq!(
        FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) - rebuilds_before,
        0,
        "a forward walk over critical bases must not rebuild (a rebuild would reset the style table and mask the leak)"
    );

    let depth = oplog.arena.get_depth(idx);
    let (_, c) = calc.get_or_create_calc(idx, depth);
    let ContainerDiffCalculator::Richtext(text) = c else {
        panic!("expected a richtext calculator");
    };
    assert_eq!(
        text.tracked_style_ids().len(),
        2 * rounds,
        "each StyleStart must appear exactly once in the style table"
    );
}

/// The StyleEnd fallback (`style_for_end_anchor`) pushes a style entry when
/// its StyleStart lies below the tracker's seed. Re-replaying that StyleEnd
/// must reuse the entry, not push another; likewise a rebuild-created entry
/// must be reused by a later re-replay.
#[test]
fn straddling_walks_never_duplicate_style_entries() {
    use crate::diff_calc::{ContainerDiffCalculator, DiffCalculator, FULL_TRACKER_REBUILD_COUNT};
    use crate::handler::HandlerTrait;

    let (doc1, doc2, doc3) = style_straddle_forks();
    // A second mark on one fork puts a StyleStart into the region the later
    // steps re-replay (the straddling mark's own StyleStart sits below every
    // base and only its StyleEnd is replayed, via the fallback).
    doc2.get_text("r")
        .mark(0, 3, "italic", true.into(), crate::cursor::PosType::Unicode)
        .unwrap();
    doc2.commit_then_renew();
    let target = LoroDoc::new_auto_commit();
    for d in [&doc1, &doc2, &doc3] {
        target
            .import(&d.export(ExportMode::updates(&target.oplog_vv())).unwrap())
            .unwrap();
    }
    let f0 = doc1.oplog_frontiers();
    let f1 = {
        let t = doc1.fork();
        t.import(&doc2.export(ExportMode::updates(&t.oplog_vv())).unwrap())
            .unwrap();
        t.oplog_frontiers()
    };
    let f2 = target.oplog_frontiers();

    let oplog = target.oplog().lock();
    let idx = target.get_text("r").idx();
    let mut calc = DiffCalculator::new(true);
    let rebuilds_before = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
    // Forward over a base that cuts between StyleStart and StyleEnd (the
    // fallback pushes), forward again (the fallback must reuse), retreat
    // (rebuild replaces the table), forward again (reuse after a rebuild).
    for w in [[&f0, &f1], [&f1, &f2], [&f2, &f1], [&f1, &f2]] {
        let before = oplog.dag.frontiers_to_vv(w[0]).unwrap();
        let after = oplog.dag.frontiers_to_vv(w[1]).unwrap();
        calc.calc_diff_internal(&oplog, &before, w[0], &after, w[1], None);

        let depth = oplog.arena.get_depth(idx);
        let (_, c) = calc.get_or_create_calc(idx, depth);
        let ContainerDiffCalculator::Richtext(text) = c else {
            panic!("expected a richtext calculator");
        };
        let mut ids = text.tracked_style_ids();
        let len = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), len, "duplicate style entry for one op id");
        assert_eq!(len, 2, "one entry per mark: the fallback's and the fork's");
    }
    assert_eq!(
        FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) - rebuilds_before,
        1,
        "only the retreating step may rebuild"
    );
}

/// Same criss-cross shape on a plain list container: the list tracker also
/// stops rebuilding once the replay base is certified critical.
#[test]
fn criss_cross_sync_never_rebuilds_the_list_tracker() {
    use crate::diff_calc::FULL_TRACKER_REBUILD_COUNT;

    let a = LoroDoc::new_auto_commit();
    a.set_peer_id(1).unwrap();
    let b = LoroDoc::new_auto_commit();
    b.set_peer_id(2).unwrap();
    a.get_list("l").insert(0, "seed").unwrap();
    a.commit_then_renew();
    b.import(&a.export(ExportMode::updates(&b.oplog_vv())).unwrap())
        .unwrap();

    let rebuilds_before = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
    for round in 0..40 {
        for (d, v) in [(&a, "x"), (&b, "y")] {
            d.get_list("l").insert(0, format!("{v}{round}")).unwrap();
            d.commit_then_renew();
        }
        exchange(&a, &b);
    }
    assert_eq!(a.get_deep_value(), b.get_deep_value());
    let rebuilds = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) - rebuilds_before;
    assert_eq!(
        rebuilds, 0,
        "concurrent list imports must not rebuild the tracker"
    );
}

#[test]
fn retained_full_text_tracker_extends_after_local_and_concurrent_edits() {
    use crate::diff_calc::FULL_TRACKER_REBUILD_COUNT;
    let (a, b) = criss_cross(12);
    let mut rebuilds = 0;
    for round in 0..40 {
        let before = a.state_frontiers();
        let original = a.get_deep_value();
        a.get_text("t").insert_unicode(round, "😀local").unwrap();
        a.commit_then_renew();
        b.get_text("t").insert_unicode(0, "remote").unwrap();
        b.commit_then_renew();
        exchange(&a, &b);
        let latest = a.state_frontiers();
        let expected = a.get_deep_value();
        let oracle = LoroDoc::new_auto_commit();
        oracle
            .import(&a.export(ExportMode::all_updates()).unwrap())
            .unwrap();
        assert_eq!(expected, oracle.get_deep_value());
        oracle.checkout(&before).unwrap();
        assert_eq!(original, oracle.get_deep_value());
        let before_rebuilds = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
        a.checkout(&before).unwrap();
        assert_eq!(a.get_deep_value(), original);
        a.checkout(&latest).unwrap();
        assert_eq!(a.get_deep_value(), expected);
        a.attach();
        rebuilds += FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) - before_rebuilds;
    }
    assert_eq!(rebuilds, 1);
}

#[test]
fn retained_text_tracker_handles_grouped_deletes_marks_and_cache_release() {
    use crate::{cursor::PosType, diff_calc::FULL_TRACKER_REBUILD_COUNT, undo::UndoManager};
    let (a, b) = criss_cross(12);
    let undo = UndoManager::new(&a);
    let mut rebuilds = 0;
    for round in 0..24 {
        if round == 12 {
            a.free_diff_calculator();
        }
        let before = a.state_frontiers();
        let original = a.get_text("t").get_richtext_value();
        undo.group_start().unwrap();
        let text = a.get_text("t");
        text.insert_unicode(0, "😀local").unwrap();
        a.commit_then_renew();
        text.delete_unicode(1, 2).unwrap();
        text.mark(0, 3, "bold", (round % 2 == 0).into(), PosType::Unicode)
            .unwrap();
        a.commit_then_renew();
        undo.group_end();
        b.get_text("t").insert_unicode(0, "remote").unwrap();
        b.commit_then_renew();
        exchange(&a, &b);
        let expected = a.get_text("t").get_richtext_value();
        let count = FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
        assert!(undo.undo().unwrap());
        let reverted = a.get_text("t").get_richtext_value();
        assert!(undo.redo().unwrap());
        assert_eq!(a.get_text("t").get_richtext_value(), expected);
        let latest = a.state_frontiers();
        undo.pause();
        a.checkout(&before).unwrap();
        assert_eq!(a.get_text("t").get_richtext_value(), original);
        a.checkout(&latest).unwrap();
        assert_eq!(a.get_text("t").get_richtext_value(), expected);
        a.attach();
        undo.resume();
        rebuilds += FULL_TRACKER_REBUILD_COUNT.with(|c| c.get()) - count;
        let oracle = LoroDoc::new_auto_commit();
        oracle
            .import(&a.export(ExportMode::Snapshot).unwrap())
            .unwrap();
        assert_eq!(oracle.get_text("t").get_richtext_value(), expected);
        assert_ne!(reverted, expected);
    }
    assert!(rebuilds <= 2, "one build per cache lifetime: {rebuilds}");
}

#[test]
fn selective_undo_preserves_later_overlapping_marks() {
    use crate::{cursor::PosType, undo::UndoManager};
    let doc = LoroDoc::new_auto_commit();
    let text = doc.get_text("t");
    text.insert_unicode(0, "abcdefghij").unwrap();
    doc.commit_then_renew();
    let a = UndoManager::new(&doc);
    let b = UndoManager::new(&doc);
    b.pause();
    text.mark(1, 9, "bold", "A".into(), PosType::Unicode)
        .unwrap();
    doc.commit_then_renew();
    a.pause();
    b.resume();
    text.mark(4, 7, "bold", "B".into(), PosType::Unicode)
        .unwrap();
    doc.commit_then_renew();
    b.pause();
    a.resume();
    assert!(a.undo().unwrap());
    assert_eq!(
        serde_json::to_value(text.get_richtext_value()).unwrap(),
        serde_json::json!([
            {"insert": "abcd"}, {"insert": "efg", "attributes": {"bold": "B"}}, {"insert": "hij"}
        ])
    );
}

/// Run with --release --ignored --nocapture incremental_import_benchmark.
/// Setup and the first (cold) import are excluded; remote never sees local edits.
#[test]
#[ignore]
fn incremental_import_benchmark() {
    use std::time::Instant;
    for retained in [false, true] {
        for unseen in [0, 2_400, 10_000] {
            let a = LoroDoc::new_auto_commit();
            a.set_peer_id(1).unwrap();
            let list = a.get_list("blocks");
            let text = a.get_text("text");
            for i in 0..5_000 {
                list.insert(i, i as i64).unwrap();
            }
            text.insert_unicode(0, &"x".repeat(5_000)).unwrap();
            a.commit_then_renew();
            let b = a.fork();
            b.set_peer_id(2).unwrap();
            for i in 0..unseen {
                list.insert((i * 7919) % list.len(), i as i64).unwrap();
                text.insert_unicode((i * 7919) % text.len_unicode(), "l")
                    .unwrap();
                a.commit_then_renew();
            }
            let mut elapsed = std::time::Duration::ZERO;
            for round in 0..51 {
                b.get_list("blocks").insert(0, round as i64).unwrap();
                b.get_text("text").insert_unicode(0, "r").unwrap();
                b.commit_then_renew();
                let update = b.export(ExportMode::updates(&a.oplog_vv())).unwrap();
                if !retained {
                    *a.import_diff_calculator.lock().unwrap() =
                        crate::diff_calc::DiffCalculator::new(false);
                }
                let start = Instant::now();
                a.import(&update).unwrap();
                if round > 0 {
                    elapsed += start.elapsed();
                }
            }
            println!(
                "retained={retained} unseen={unseen}: {:.3} ms/import (50 warm imports)",
                elapsed.as_secs_f64() * 1000.0 / 50.0
            );
        }
    }
}

#[test]
fn incremental_import_matches_fresh_diffs_and_events() {
    use crate::{cursor::PosType, diff_calc::DiffCalculator};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::sync::{Arc, Mutex};
    let reused_before = crate::diff_calc::IMPORT_TRACKER_REUSE_COUNT.with(|c| c.get());
    for seed in 0..12 {
        let mut rng = StdRng::seed_from_u64(seed);
        let docs: Vec<_> = (1..=3)
            .map(|peer| {
                let pair = [LoroDoc::new_auto_commit(), LoroDoc::new_auto_commit()];
                for d in &pair {
                    d.set_peer_id(peer).unwrap();
                    d.get_text("t");
                    d.get_list("l");
                }
                pair
            })
            .collect();
        let events: Vec<_> = docs
            .iter()
            .map(|pair| {
                pair.iter()
                    .map(|d| {
                        let events = Arc::new(Mutex::new(Vec::new()));
                        let captured = events.clone();
                        let sub = d.subscribe_root(Arc::new(move |e| {
                            let mut diffs: Vec<_> =
                                e.events.iter().map(|c| format!("{c:?}")).collect();
                            diffs.sort();
                            captured.lock().unwrap().push(format!(
                                "{:?}/{:?}/{:?}/{:?}/{diffs:?}",
                                e.event_meta.from,
                                e.event_meta.to,
                                e.event_meta.origin,
                                e.event_meta.by
                            ));
                        }));
                        (events, sub)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut calculators: Vec<_> = (0..3).map(|_| DiffCalculator::new_import()).collect();
        for step in 0..300 {
            let p = rng.gen_range(0..3);
            if rng.gen_bool(0.4) {
                let q = (p + rng.gen_range(1..3)) % 3;
                let before = docs[p][0].oplog_vv();
                let frontiers = docs[p][0].oplog_frontiers();
                let bytes = docs[q][0].export(ExportMode::updates(&before)).unwrap();
                // The oracle always imports with the original, uncached calculator.
                *docs[p][1].import_diff_calculator.lock().unwrap() = DiffCalculator::new(false);
                for d in &docs[p] {
                    d.import(&bytes).unwrap();
                    if step % 11 == 0 {
                        d.import(&bytes).unwrap();
                    }
                }
                let oplog = docs[p][0].oplog.lock();
                let args = |calc: &mut DiffCalculator| {
                    let (mut diff, mode) = calc.calc_diff_internal(
                        &oplog,
                        &before,
                        &frontiers,
                        oplog.vv(),
                        oplog.frontiers(),
                        None,
                    );
                    diff.sort_by_key(|d| d.idx);
                    format!("{mode:?}/{diff:?}")
                };
                assert_eq!(
                    args(&mut calculators[p]),
                    args(&mut DiffCalculator::new(false)),
                    "seed={seed} step={step}"
                );
            } else {
                let len = docs[p][0].get_text("t").len_unicode();
                let llen = docs[p][0].get_list("l").len();
                let choice = rng.gen_range(0..5);
                let pos = rng.gen_range(0..=len);
                let lpos = rng.gen_range(0..=llen);
                for d in &docs[p] {
                    match choice {
                        0 => d.get_text("t").insert_unicode(pos, "x🦀").unwrap(),
                        1 if len > 0 => {
                            d.get_text("t").delete_unicode(pos.min(len - 1), 1).unwrap()
                        }
                        2 if len > 0 => d
                            .get_text("t")
                            .mark(0, len, "bold", (step % 2 == 0).into(), PosType::Unicode)
                            .unwrap(),
                        3 => d.get_list("l").insert(lpos, step as i64).unwrap(),
                        4 if llen > 0 => d.get_list("l").delete(lpos.min(llen - 1), 1).unwrap(),
                        _ => {}
                    }
                    d.commit_then_renew();
                }
            }
            for (i, pair) in docs.iter().enumerate() {
                assert_eq!(pair[0].get_deep_value(), pair[1].get_deep_value());
                assert_eq!(
                    pair[0].get_text("t").get_richtext_value(),
                    pair[1].get_text("t").get_richtext_value()
                );
                assert_eq!(
                    *events[i][0].0.lock().unwrap(),
                    *events[i][1].0.lock().unwrap(),
                    "seed={seed} step={step}"
                );
            }
        }
    }
    assert!(crate::diff_calc::IMPORT_TRACKER_REUSE_COUNT.with(|c| c.get()) > reused_before);
}

#[test]
fn docstate_seeded_text_undo_avoids_full_rebuild_and_seeds_empty_container() {
    use crate::{cursor::PosType, diff_calc::RICHTEXT_FULL_TRACKER_REBUILD_COUNT, undo::UndoManager, HandlerTrait};

    let origin = LoroDoc::new_auto_commit();
    origin.set_peer_id(1).unwrap();
    let origin_text = origin.get_text("t");
    origin_text.insert_unicode(0, "hello world").unwrap();
    origin.commit_then_renew();
    origin_text.delete_unicode(5, 6).unwrap();
    origin_text.insert_unicode(5, " seeded").unwrap();
    origin_text
        .mark(0, 5, "bold", true.into(), PosType::Unicode)
        .unwrap();
    origin.commit_then_renew();
    let snap = origin.export(ExportMode::Snapshot).unwrap();

    let doc = LoroDoc::new_auto_commit();
    doc.set_peer_id(2).unwrap();
    doc.import(&snap).unwrap();
    let text = doc.get_text("t");
    let cid = text.id();
    let rebuilds_before = RICHTEXT_FULL_TRACKER_REBUILD_COUNT.with(|c| c.get());
    assert!(!doc.has_text_undo_tracker(&cid));

    doc.prepare_text_undo_from_state(&cid);
    assert!(doc.has_text_undo_tracker(&cid));
    assert!(doc.text_undo_tracker_is_seeded(&cid));
    assert_eq!(doc.text_full_tracker_rebuild_count(), rebuilds_before);

    let undo = UndoManager::new(&doc);
    text.delete_unicode(0, 5).unwrap();
    doc.commit_then_renew();
    doc.advance_text_undo_if_ready(&cid);
    let after_del = text.get_richtext_value();
    assert_eq!(text.to_string(), " seeded");

    assert!(undo.undo().unwrap());
    doc.advance_text_undo_if_ready(&cid);
    let after_undo = text.get_richtext_value();
    assert_eq!(text.to_string(), "hello seeded");

    assert!(undo.redo().unwrap());
    doc.advance_text_undo_if_ready(&cid);
    let after_redo = text.get_richtext_value();
    assert_eq!(text.to_string(), " seeded");

    assert_eq!(doc.text_full_tracker_rebuild_count(), rebuilds_before);
    assert!(doc.text_undo_tracker_is_seeded(&cid));

    // Independent unseeded oracle replaying the exact same steps.
    let oracle = LoroDoc::new_auto_commit();
    oracle.set_peer_id(2).unwrap();
    oracle.import(&snap).unwrap();
    let oracle_text = oracle.get_text("t");
    let oracle_undo = UndoManager::new(&oracle);
    oracle_text.delete_unicode(0, 5).unwrap();
    oracle.commit_then_renew();
    assert_eq!(after_del, oracle_text.get_richtext_value());
    assert!(oracle_undo.undo().unwrap());
    assert_eq!(after_undo, oracle_text.get_richtext_value());
    assert!(oracle_undo.redo().unwrap());
    assert_eq!(after_redo, oracle_text.get_richtext_value());

    // Untouched empty container in a non-empty restored doc seeds without a full rebuild.
    let map_doc = LoroDoc::new_auto_commit();
    map_doc.set_peer_id(1).unwrap();
    let meta = map_doc.get_map("meta");
    for i in 0..10 {
        meta.insert(&format!("k{i}"), i).unwrap();
    }
    map_doc.commit_then_renew();
    let map_snap = map_doc.export(ExportMode::Snapshot).unwrap();

    let empty_doc = LoroDoc::new_auto_commit();
    empty_doc.set_peer_id(2).unwrap();
    empty_doc.import(&map_snap).unwrap();
    let empty_text = empty_doc.get_text("empty_text");
    let empty_cid = empty_text.id();
    assert!(!empty_doc.has_text_undo_tracker(&empty_cid));

    let empty_undo = UndoManager::new(&empty_doc);
    let rebuilds_empty = empty_doc.text_full_tracker_rebuild_count();
    empty_doc.prepare_text_undo_from_state(&empty_cid);
    assert!(empty_doc.has_text_undo_tracker(&empty_cid));
    assert!(empty_doc.text_undo_tracker_is_seeded(&empty_cid));
    assert_eq!(empty_doc.text_full_tracker_rebuild_count(), rebuilds_empty);

    empty_text.insert_unicode(0, "seeded empty").unwrap();
    empty_doc.commit_then_renew();
    empty_doc.advance_text_undo_if_ready(&empty_cid);
    let empty_after_ins = empty_text.get_richtext_value();
    assert_eq!(empty_text.to_string(), "seeded empty");

    assert!(empty_undo.undo().unwrap());
    empty_doc.advance_text_undo_if_ready(&empty_cid);
    let empty_after_undo = empty_text.get_richtext_value();
    assert_eq!(empty_text.to_string(), "");

    assert!(empty_undo.redo().unwrap());
    empty_doc.advance_text_undo_if_ready(&empty_cid);
    let empty_after_redo = empty_text.get_richtext_value();
    assert_eq!(empty_text.to_string(), "seeded empty");
    assert_eq!(empty_doc.text_full_tracker_rebuild_count(), rebuilds_empty);

    let empty_oracle = LoroDoc::new_auto_commit();
    empty_oracle.set_peer_id(2).unwrap();
    empty_oracle.import(&map_snap).unwrap();
    let eo_text = empty_oracle.get_text("empty_text");
    let eo_undo = UndoManager::new(&empty_oracle);
    eo_text.insert_unicode(0, "seeded empty").unwrap();
    empty_oracle.commit_then_renew();
    assert_eq!(empty_after_ins, eo_text.get_richtext_value());
    assert!(eo_undo.undo().unwrap());
    assert_eq!(empty_after_undo, eo_text.get_richtext_value());
    assert!(eo_undo.redo().unwrap());
    assert_eq!(empty_after_redo, eo_text.get_richtext_value());
}

#[test]
fn docstate_seeded_text_undo_deletes_pre_v0_multibyte_and_style_anchors() {
    use crate::{cursor::PosType, undo::UndoManager, HandlerTrait};

    let origin = LoroDoc::new_auto_commit();
    origin.set_peer_id(1).unwrap();
    let t = origin.get_text("r");
    t.insert_unicode(0, "hello 😀 café 世界 world").unwrap();
    t.mark(0, 5, "bold", true.into(), PosType::Unicode).unwrap();
    t.mark(6, 15, "italic", true.into(), PosType::Unicode).unwrap();
    t.delete_unicode(15, 6).unwrap();
    t.insert_unicode(15, " galaxy").unwrap();
    t.mark(16, 22, "link", "https://example.com".into(), PosType::Unicode)
        .unwrap();
    t.unmark(2, 4, "bold", PosType::Unicode).unwrap();
    origin.commit_then_renew();
    assert_eq!(t.to_string(), "hello 😀 café 世界 galaxy");

    let snap = origin.export(ExportMode::Snapshot).unwrap();
    let v0 = origin.oplog_vv();

    let doc = LoroDoc::new_auto_commit();
    doc.set_peer_id(2).unwrap();
    doc.import(&snap).unwrap();
    let text = doc.get_text("r");
    let cid = text.id();
    let undo = UndoManager::new(&doc);
    let rebuilds_before = doc.text_full_tracker_rebuild_count();

    doc.prepare_text_undo_from_state(&cid);
    assert!(doc.text_undo_tracker_is_seeded(&cid));

    // Delete 3..17 ("lo 😀 café 世界 g"), crossing unmark end (4), bold end (5),
    // italic (6..15), and link start (16).
    text.delete_unicode(3, 14).unwrap();
    doc.commit_then_renew();
    doc.advance_text_undo_if_ready(&cid);
    assert_eq!(text.to_string(), "helalaxy");

    // Insert multi-byte text and apply a style spanning pre-V0 and post-V0 runs.
    text.insert_unicode(3, "🦀").unwrap();
    text.mark(0, 6, "underline", true.into(), PosType::Unicode)
        .unwrap();
    doc.commit_then_renew();
    doc.advance_text_undo_if_ready(&cid);
    assert_eq!(text.to_string(), "hel🦀alaxy");

    // Concurrent remote edit >= V0 adding styled text.
    let remote_t = origin.get_text("r");
    remote_t.insert_unicode(0, "PRE ").unwrap();
    remote_t
        .mark(0, 3, "bold", true.into(), PosType::Unicode)
        .unwrap();
    origin.commit_then_renew();
    let remote_upd = origin.export(ExportMode::updates(&v0)).unwrap();
    doc.import(&remote_upd).unwrap();
    doc.advance_text_undo_if_ready(&cid);

    let step0 = (text.to_string(), text.get_richtext_value());
    assert!(undo.undo().unwrap());
    doc.advance_text_undo_if_ready(&cid);
    let step1 = (text.to_string(), text.get_richtext_value());

    assert!(undo.undo().unwrap());
    doc.advance_text_undo_if_ready(&cid);
    let step2 = (text.to_string(), text.get_richtext_value());
    assert_eq!(step2.0, "PRE hello 😀 café 世界 galaxy");

    assert!(undo.redo().unwrap());
    doc.advance_text_undo_if_ready(&cid);
    let step3 = (text.to_string(), text.get_richtext_value());

    assert!(undo.redo().unwrap());
    doc.advance_text_undo_if_ready(&cid);
    let step4 = (text.to_string(), text.get_richtext_value());
    assert_ne!(step1.0, step2.0);
    assert_eq!(step4, step0);

    assert_eq!(doc.text_full_tracker_rebuild_count(), rebuilds_before);
    assert!(doc.text_undo_tracker_is_seeded(&cid));

    // Independent unseeded oracle starting from the exact same initial snapshot & peer id.
    let oracle = LoroDoc::new_auto_commit();
    oracle.set_peer_id(2).unwrap();
    oracle.import(&snap).unwrap();
    let o_text = oracle.get_text("r");
    let o_undo = UndoManager::new(&oracle);
    o_text.delete_unicode(3, 14).unwrap();
    oracle.commit_then_renew();
    o_text.insert_unicode(3, "🦀").unwrap();
    o_text
        .mark(0, 6, "underline", true.into(), PosType::Unicode)
        .unwrap();
    oracle.commit_then_renew();
    oracle.import(&remote_upd).unwrap();

    assert_eq!(step0, (o_text.to_string(), o_text.get_richtext_value()));
    assert!(o_undo.undo().unwrap());
    assert_eq!(step1, (o_text.to_string(), o_text.get_richtext_value()));
    assert!(o_undo.undo().unwrap());
    assert_eq!(step2, (o_text.to_string(), o_text.get_richtext_value()));
    assert!(o_undo.redo().unwrap());
    assert_eq!(step3, (o_text.to_string(), o_text.get_richtext_value()));
    assert!(o_undo.redo().unwrap());
    assert_eq!(step4, (o_text.to_string(), o_text.get_richtext_value()));
}

#[test]
fn docstate_seeded_text_undo_soundness_fallback_on_pre_v0_concurrent_op_and_checkout() {
    use crate::{undo::UndoManager, HandlerTrait};

    // Part A: concurrent < V0 op touching pre-V0 tombstones triggers fallback rebuild.
    let p1 = LoroDoc::new_auto_commit();
    p1.set_peer_id(1).unwrap();
    p1.get_text("t").insert_unicode(0, "AA_P1DEAD_BB").unwrap();
    p1.commit_then_renew();
    let base_snap = p1.export(ExportMode::Snapshot).unwrap();

    let p2 = LoroDoc::new_auto_commit();
    p2.set_peer_id(2).unwrap();
    p2.import(&base_snap).unwrap();

    p1.get_text("t").insert_unicode(9, "_P1KEEP").unwrap();
    p1.commit_then_renew();
    p2.get_text("t").insert_unicode(9, "_P2DEAD_P2KEEP").unwrap();
    p2.commit_then_renew();
    exchange(&p1, &p2);
    let pre_delete_snap = p1.export(ExportMode::Snapshot).unwrap();
    let pre_delete_frontiers = p1.oplog_frontiers();

    p1.get_text("t").delete_unicode(2, 7).unwrap();
    p1.commit_then_renew();
    let p2_text = p2.get_text("t").to_string();
    let p2_dead_pos = p2_text.find("_P2DEAD").unwrap();
    let p2_dead_scalar = p2_text[..p2_dead_pos].chars().count();
    p2.get_text("t").delete_unicode(p2_dead_scalar, 7).unwrap();
    p2.commit_then_renew();
    exchange(&p1, &p2);
    let snap_v0 = p1.export(ExportMode::Snapshot).unwrap();

    let stale = LoroDoc::new_auto_commit();
    stale.set_peer_id(5).unwrap();
    stale.import(&pre_delete_snap).unwrap();
    stale.get_text("t").insert_unicode(5, "STALE5").unwrap();
    stale.commit_then_renew();
    let stale_upd = stale.export(ExportMode::all_updates()).unwrap();

    let doc_a = LoroDoc::new_auto_commit();
    doc_a.set_peer_id(10).unwrap();
    doc_a.import(&snap_v0).unwrap();
    let text_a = doc_a.get_text("t");
    let cid_a = text_a.id();
    let undo_a = UndoManager::new(&doc_a);
    let rebuilds_a = doc_a.text_full_tracker_rebuild_count();

    doc_a.prepare_text_undo_from_state(&cid_a);
    assert!(doc_a.text_undo_tracker_is_seeded(&cid_a));

    text_a.delete_unicode(1, 2).unwrap();
    doc_a.commit_then_renew();
    doc_a.advance_text_undo_if_ready(&cid_a);
    doc_a.import(&stale_upd).unwrap();
    let a_before_undo = (text_a.to_string(), text_a.get_richtext_value());

    assert!(undo_a.undo().unwrap());
    assert_eq!(doc_a.text_full_tracker_rebuild_count(), rebuilds_a + 1);
    assert!(!doc_a.text_undo_tracker_is_seeded(&cid_a));
    let a_after_undo = (text_a.to_string(), text_a.get_richtext_value());
    assert_ne!(a_after_undo.0, a_before_undo.0);

    assert!(undo_a.redo().unwrap());
    let a_after_redo = (text_a.to_string(), text_a.get_richtext_value());
    assert_eq!(a_after_redo, a_before_undo);
    assert_eq!(doc_a.text_full_tracker_rebuild_count(), rebuilds_a + 1);

    // Independent unseeded oracle for Part A.
    let oracle_a = LoroDoc::new_auto_commit();
    oracle_a.set_peer_id(10).unwrap();
    oracle_a.import(&snap_v0).unwrap();
    let oa_text = oracle_a.get_text("t");
    let oa_undo = UndoManager::new(&oracle_a);
    oa_text.delete_unicode(1, 2).unwrap();
    oracle_a.commit_then_renew();
    oracle_a.import(&stale_upd).unwrap();
    assert_eq!(a_before_undo, (oa_text.to_string(), oa_text.get_richtext_value()));
    assert!(oa_undo.undo().unwrap());
    assert_eq!(a_after_undo, (oa_text.to_string(), oa_text.get_richtext_value()));
    assert!(oa_undo.redo().unwrap());
    assert_eq!(a_after_redo, (oa_text.to_string(), oa_text.get_richtext_value()));

    // Part B: explicit checkout(< V0) drops the seeded tracker and rebuilds once.
    let doc_b = LoroDoc::new_auto_commit();
    doc_b.set_peer_id(11).unwrap();
    doc_b.import(&snap_v0).unwrap();
    let text_b = doc_b.get_text("t");
    let cid_b = text_b.id();
    let rebuilds_b = doc_b.text_full_tracker_rebuild_count();

    doc_b.prepare_text_undo_from_state(&cid_b);
    assert!(doc_b.text_undo_tracker_is_seeded(&cid_b));
    let latest_frontiers = doc_b.oplog_frontiers();
    let latest_val = text_b.get_richtext_value();

    doc_b.checkout(&pre_delete_frontiers).unwrap();
    assert_eq!(doc_b.text_full_tracker_rebuild_count(), rebuilds_b + 1);
    assert!(!doc_b.text_undo_tracker_is_seeded(&cid_b));

    let oracle_checkout = LoroDoc::new_auto_commit();
    oracle_checkout.import(&snap_v0).unwrap();
    oracle_checkout.checkout(&pre_delete_frontiers).unwrap();
    assert_eq!(
        text_b.get_richtext_value(),
        oracle_checkout.get_text("t").get_richtext_value()
    );

    doc_b.checkout(&latest_frontiers).unwrap();
    assert_eq!(text_b.get_richtext_value(), latest_val);
}
