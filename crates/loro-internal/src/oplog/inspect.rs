use std::fmt;

use loro_common::{ContainerID, ContainerType, Counter, HasCounterSpan, LoroValue, PeerID, ID};
use rle::{HasLength, Sliceable};
use rustc_hash::FxHashMap;

use crate::{
    arena::SharedArena,
    container::{
        idx::ContainerIdx,
        list::list_op::{DeleteSpan, DeleteSpanWithId, InnerListOp},
    },
    op::{InnerContent, Op},
    OpLog, VersionVector,
};

/// Lazy borrowed handle to the `LoroValue` slice inserted by a list operation.
pub struct InspectedListValues<'a> {
    arena: &'a SharedArena,
    range: std::ops::Range<usize>,
}

impl fmt::Debug for InspectedListValues<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InspectedListValues")
            .field("len", &self.range.len())
            .finish()
    }
}

impl<'a> InspectedListValues<'a> {
    /// Number of inserted elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.range.len()
    }

    /// Whether this insertion has zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// Borrows the inserted values without cloning them.
    #[inline]
    pub fn with_values<R>(&self, f: impl FnOnce(&[LoroValue]) -> R) -> R {
        self.arena.with_values(self.range.clone(), f)
    }

    /// Appends clones of the inserted values into `dst`.
    #[inline]
    pub fn extend_into(&self, dst: &mut Vec<LoroValue>) {
        self.arena
            .with_values(self.range.clone(), |slice| dst.extend_from_slice(slice));
    }

    /// Clones the inserted values into a fresh `Vec`.
    #[inline]
    pub fn to_vec(&self) -> Vec<LoroValue> {
        self.arena.get_values(self.range.clone())
    }
}

/// Borrowed view of an operation's payload during direct [`OpLog`] inspection.
#[derive(Debug)]
pub enum InspectedOpContent<'a> {
    /// Insertion into a `LoroList`.
    ListInsert {
        /// Insertion index in the list at the time the op was created.
        pos: u32,
        /// Lazy handle to the inserted values in the arena.
        values: InspectedListValues<'a>,
    },
    /// Deletion from a `LoroList`.
    ListDelete {
        /// Deletion position in the list.
        pos: i32,
        /// Signed deletion length.
        len: i32,
        /// Starting operation ID of the deleted span.
        start_id: ID,
    },
    /// Insertion into a `LoroText`, borrowing UTF-8 text directly from the OpLog.
    TextInsert {
        /// Insertion Unicode index in the text at the time the op was created.
        pos: u32,
        /// Borrowed UTF-8 text slice.
        text: &'a str,
    },
    /// Deletion from a `LoroText`.
    TextDelete {
        /// Deletion position in the text.
        pos: i32,
        /// Signed deletion length.
        len: i32,
        /// Starting operation ID of the deleted span.
        start_id: ID,
    },
    /// Rich-text style mark (`StyleStart` or `StyleEnd`) on a `LoroText`.
    TextMark,
    /// Any other operation type (Map, MovableList, Tree, Counter, Unknown, etc.).
    Other,
}

/// Borrowed view of one operation during direct [`OpLog`] inspection.
#[derive(Debug)]
pub struct InspectedOp<'a> {
    /// Peer that authored the operation.
    pub peer: PeerID,
    /// Starting counter of the operation.
    pub counter: Counter,
    /// Target container ID.
    pub container: &'a ContainerID,
    /// Borrowed operation payload.
    pub content: InspectedOpContent<'a>,
}

fn refine_vv(vv: &VersionVector, oplog: &OpLog) -> VersionVector {
    let mut refined = VersionVector::new();
    for (&peer, &counter) in vv.iter() {
        if counter <= 0 {
            continue;
        }
        let end = oplog.vv().get(&peer).copied().unwrap_or(0);
        if end <= counter {
            refined.insert(peer, end);
        } else {
            refined.insert(peer, counter);
        }
    }
    refined
}

fn visit_ops<'a, E>(
    peer: PeerID,
    ops: impl Iterator<Item = &'a Op>,
    arena: &'a SharedArena,
    container_cache: &mut FxHashMap<ContainerIdx, ContainerID>,
    visitor: &mut impl FnMut(InspectedOp<'_>) -> Result<(), E>,
) -> Result<(), E> {
    for Op {
        counter,
        container,
        content,
    } in ops
    {
        let container_id = container_cache
            .entry(*container)
            .or_insert_with(|| arena.get_container_id(*container).unwrap());
        let inspected_content = match (container_id.container_type(), content) {
            (ContainerType::List, InnerContent::List(list)) => match list {
                InnerListOp::Insert { slice, pos } => InspectedOpContent::ListInsert {
                    pos: *pos as u32,
                    values: InspectedListValues {
                        arena,
                        range: slice.0.start as usize..slice.0.end as usize,
                    },
                },
                InnerListOp::Delete(DeleteSpanWithId {
                    id_start,
                    span: DeleteSpan { pos, signed_len },
                }) => InspectedOpContent::ListDelete {
                    pos: *pos as i32,
                    len: *signed_len as i32,
                    start_id: *id_start,
                },
                _ => InspectedOpContent::Other,
            },
            (ContainerType::Text, InnerContent::List(list)) => match list {
                InnerListOp::InsertText { slice, pos, .. } => {
                    let text = std::str::from_utf8(slice.as_bytes())
                        .expect("valid UTF-8 in LoroText insert op");
                    InspectedOpContent::TextInsert { pos: *pos, text }
                }
                InnerListOp::Delete(DeleteSpanWithId {
                    id_start,
                    span: DeleteSpan { pos, signed_len },
                }) => InspectedOpContent::TextDelete {
                    pos: *pos as i32,
                    len: *signed_len as i32,
                    start_id: *id_start,
                },
                InnerListOp::StyleStart { .. } | InnerListOp::StyleEnd => {
                    InspectedOpContent::TextMark
                }
                _ => InspectedOpContent::Other,
            },
            _ => InspectedOpContent::Other,
        };
        visitor(InspectedOp {
            peer,
            counter: *counter,
            container: container_id,
            content: inspected_content,
        })?;
    }
    Ok(())
}

impl OpLog {
    /// Visits every operation in `(start_vv, end_vv]` directly from the OpLog without
    /// allocating intermediate `JsonSchema` trees or copying text insertion strings.
    ///
    /// Operations are visited in peer-by-peer change order (not globally sorted by Lamport).
    /// Returning `Err(e)` from `visitor` stops traversal immediately and returns `Err(e)`.
    pub fn inspect_ops<E>(
        &self,
        start_vv: &VersionVector,
        end_vv: &VersionVector,
        mut visitor: impl FnMut(InspectedOp<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut start_vv = start_vv;
        let _temp: Option<VersionVector>;
        if !self.dag.shallow_since_vv().is_empty() {
            let mut include_all = true;
            for (peer, counter) in self.dag.shallow_since_vv().iter() {
                if start_vv.get(peer).unwrap_or(&0) < counter {
                    include_all = false;
                    break;
                }
            }
            if !include_all {
                let mut vv = start_vv.clone();
                for (&peer, &counter) in self.dag.shallow_since_vv().iter() {
                    vv.extend_to_include_end_id(ID::new(peer, counter));
                }
                _temp = Some(vv);
                start_vv = _temp.as_ref().unwrap();
            }
        }

        let actual_start_vv = refine_vv(start_vv, self);
        let actual_end_vv = refine_vv(end_vv, self);
        let mut container_cache: FxHashMap<ContainerIdx, ContainerID> = FxHashMap::default();

        for change in self.iter_changes_peer_by_peer(&actual_start_vv, &actual_end_vv) {
            let peer = change.id.peer;
            let start_cnt = actual_start_vv.get(&peer).copied().unwrap_or(0);
            let end_cnt = actual_end_vv.get(&peer).copied().unwrap_or(0);
            if change.id.counter < start_cnt {
                if change.ctr_end() <= start_cnt {
                    continue;
                }
                let offset = (start_cnt - change.id.counter) as usize;
                let to = change
                    .atom_len()
                    .min((end_cnt - change.id.counter) as usize);
                if offset >= to {
                    continue;
                }
                let sliced = change.slice(offset, to);
                visit_ops(
                    peer,
                    sliced.ops.iter(),
                    &self.arena,
                    &mut container_cache,
                    &mut visitor,
                )?;
            } else if change.ctr_end() > end_cnt {
                if end_cnt <= change.id.counter {
                    continue;
                }
                let len = (end_cnt - change.id.counter) as usize;
                let sliced = change.slice(0, len);
                visit_ops(
                    peer,
                    sliced.ops.iter(),
                    &self.arena,
                    &mut container_cache,
                    &mut visitor,
                )?;
            } else {
                visit_ops(
                    peer,
                    change.ops.iter(),
                    &self.arena,
                    &mut container_cache,
                    &mut visitor,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::{
        cursor::PosType,
        encoding::ExportMode,
        json::{JsonOpContent, ListOp, TextOp},
        LoroDoc, ToJson, VersionVector,
    };
    use loro_common::{LoroValue, ID};

    use super::{InspectedOpContent, OpLog};

    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum NormalizedOp {
        ListInsert {
            peer: u64,
            counter: i32,
            container: String,
            pos: u32,
            values_json: Vec<String>,
        },
        ListDelete {
            peer: u64,
            counter: i32,
            container: String,
            pos: i32,
            len: i32,
            start_id: ID,
        },
        TextInsert {
            peer: u64,
            counter: i32,
            container: String,
            pos: u32,
            text: String,
        },
        TextDelete {
            peer: u64,
            counter: i32,
            container: String,
            pos: i32,
            len: i32,
            start_id: ID,
        },
        TextMark {
            peer: u64,
            counter: i32,
            container: String,
        },
        Other {
            peer: u64,
            counter: i32,
            container: String,
        },
    }

    fn collect_via_json(doc: &LoroDoc, start: &VersionVector, end: &VersionVector) -> Vec<NormalizedOp> {
        let schema = doc.export_json_updates(start, end, false);
        let mut out = Vec::new();
        for change in schema.changes {
            let peer = change.id.peer;
            for op in change.ops {
                let container = op.container.to_string();
                let norm = match op.content {
                    JsonOpContent::List(ListOp::Insert { pos, value }) => NormalizedOp::ListInsert {
                        peer,
                        counter: op.counter,
                        container,
                        pos,
                        values_json: value
                            .into_iter()
                            .map(|v| serde_json::to_string(&v.to_json_value()).unwrap())
                            .collect(),
                    },
                    JsonOpContent::List(ListOp::Delete { pos, len, start_id }) => {
                        NormalizedOp::ListDelete {
                            peer,
                            counter: op.counter,
                            container,
                            pos,
                            len,
                            start_id,
                        }
                    }
                    JsonOpContent::Text(TextOp::Insert { pos, text }) => NormalizedOp::TextInsert {
                        peer,
                        counter: op.counter,
                        container,
                        pos,
                        text,
                    },
                    JsonOpContent::Text(TextOp::Delete { pos, len, start_id }) => {
                        NormalizedOp::TextDelete {
                            peer,
                            counter: op.counter,
                            container,
                            pos,
                            len,
                            start_id,
                        }
                    }
                    JsonOpContent::Text(TextOp::Mark { .. } | TextOp::MarkEnd) => {
                        NormalizedOp::TextMark {
                            peer,
                            counter: op.counter,
                            container,
                        }
                    }
                    _ => NormalizedOp::Other {
                        peer,
                        counter: op.counter,
                        container,
                    },
                };
                out.push(norm);
            }
        }
        out.sort();
        out
    }

    fn collect_via_inspect(
        doc: &LoroDoc,
        start: &VersionVector,
        end: &VersionVector,
    ) -> Vec<NormalizedOp> {
        let mut out = Vec::new();
        doc.inspect_ops(start, end, |op| -> Result<(), ()> {
            let container = op.container.to_string();
            let norm = match op.content {
                InspectedOpContent::ListInsert { pos, values } => {
                    let mut collected = Vec::new();
                    values.extend_into(&mut collected);
                    assert_eq!(collected.len(), values.len());
                    assert_eq!(collected, values.to_vec());
                    values.with_values(|borrowed| assert_eq!(borrowed, collected.as_slice()));
                    NormalizedOp::ListInsert {
                        peer: op.peer,
                        counter: op.counter,
                        container,
                        pos,
                        values_json: collected
                            .into_iter()
                            .map(|v| serde_json::to_string(&v.to_json_value()).unwrap())
                            .collect(),
                    }
                }
                InspectedOpContent::ListDelete { pos, len, start_id } => NormalizedOp::ListDelete {
                    peer: op.peer,
                    counter: op.counter,
                    container,
                    pos,
                    len,
                    start_id,
                },
                InspectedOpContent::TextInsert { pos, text } => NormalizedOp::TextInsert {
                    peer: op.peer,
                    counter: op.counter,
                    container,
                    pos,
                    text: text.to_owned(),
                },
                InspectedOpContent::TextDelete { pos, len, start_id } => NormalizedOp::TextDelete {
                    peer: op.peer,
                    counter: op.counter,
                    container,
                    pos,
                    len,
                    start_id,
                },
                InspectedOpContent::TextMark => NormalizedOp::TextMark {
                    peer: op.peer,
                    counter: op.counter,
                    container,
                },
                InspectedOpContent::Other => NormalizedOp::Other {
                    peer: op.peer,
                    counter: op.counter,
                    container,
                },
            };
            out.push(norm);
            Ok(())
        })
        .unwrap();
        out.sort();
        out
    }

    #[test]
    fn inspect_ops_matches_json_export_across_full_and_partial_ranges() {
        let doc_a = LoroDoc::new();
        doc_a.set_peer_id(1).unwrap();
        let text_a = doc_a.get_text("chars");
        let list_a = doc_a.get_list("structure");
        let map_a = doc_a.get_map("meta");

        text_a
            .insert(0, "hello\u{2029}world café 😀", PosType::Unicode)
            .unwrap();
        list_a.insert(0, LoroValue::String("ev1".into())).unwrap();
        list_a.insert(1, LoroValue::I64(42)).unwrap();
        map_a.insert("k", "v").unwrap();
        doc_a.commit_then_renew();
        let v1 = doc_a.oplog_vv();

        text_a.delete(2, 3, PosType::Unicode).unwrap();
        text_a
            .mark(0, 4, "bold", true.into(), PosType::Unicode)
            .unwrap();
        list_a.delete(0, 1).unwrap();
        doc_a.commit_then_renew();
        let v2 = doc_a.oplog_vv();
        let f2 = doc_a.oplog_frontiers();

        // Concurrent peer with multi-op commits.
        let doc_b = LoroDoc::new();
        doc_b.set_peer_id(2).unwrap();
        doc_b
            .import(&doc_a.export(ExportMode::Snapshot).unwrap())
            .unwrap();
        doc_b
            .get_text("chars")
            .insert(0, "prefix-", PosType::Unicode)
            .unwrap();
        doc_b.get_list("structure").insert(0, "ev2").unwrap();
        doc_b.commit_then_renew();

        doc_a
            .import(&doc_b.export(ExportMode::Snapshot).unwrap())
            .unwrap();
        let v_all = doc_a.oplog_vv();

        // Full history (0..v_all)
        let empty = VersionVector::default();
        assert_eq!(
            collect_via_inspect(&doc_a, &empty, &v_all),
            collect_via_json(&doc_a, &empty, &v_all)
        );
        // Incremental delta (v1..v_all)
        assert_eq!(
            collect_via_inspect(&doc_a, &v1, &v_all),
            collect_via_json(&doc_a, &v1, &v_all)
        );
        // Sub-range (v1..v2)
        assert_eq!(
            collect_via_inspect(&doc_a, &v1, &v2),
            collect_via_json(&doc_a, &v1, &v2)
        );

        // Mid-change sliced counter bounds (slicing inside InsertText)
        let mut mid_start = VersionVector::new();
        mid_start.insert(1, 3);
        let mut mid_end = VersionVector::new();
        mid_end.insert(1, 10);
        assert_eq!(
            collect_via_inspect(&doc_a, &mid_start, &mid_end),
            collect_via_json(&doc_a, &mid_start, &mid_end)
        );

        // Negative and out-of-bounds counters clamped identically.
        let mut neg = VersionVector::new();
        neg.insert(1, -5);
        let mut huge = VersionVector::new();
        huge.insert(1, 99999);
        huge.insert(2, 99999);
        assert_eq!(
            collect_via_inspect(&doc_a, &neg, &huge),
            collect_via_json(&doc_a, &neg, &huge)
        );

        // Snapshot round-trip + shallow snapshot clamping.
        let snap = doc_a.export(ExportMode::Snapshot).unwrap();
        let restored = LoroDoc::new();
        restored.import(&snap).unwrap();
        assert_eq!(
            collect_via_inspect(&restored, &empty, &restored.oplog_vv()),
            collect_via_json(&restored, &empty, &restored.oplog_vv())
        );

        let shallow_bytes = doc_a
            .export(ExportMode::shallow_snapshot(&f2))
            .unwrap();
        let shallow = LoroDoc::new();
        shallow.import(&shallow_bytes).unwrap();
        assert_eq!(
            collect_via_inspect(&shallow, &empty, &shallow.oplog_vv()),
            collect_via_json(&shallow, &empty, &shallow.oplog_vv())
        );
    }

    #[test]
    fn inspect_ops_short_circuits_on_error() {
        let doc = LoroDoc::new();
        doc.set_peer_id(1).unwrap();
        doc.get_text("chars")
            .insert(0, "abc", PosType::Unicode)
            .unwrap();
        doc.commit_then_renew();
        doc.get_text("chars")
            .insert(3, "def", PosType::Unicode)
            .unwrap();
        doc.commit_then_renew();
        doc.get_map("foreign").insert("x", 1).unwrap();
        doc.commit_then_renew();

        let mut seen = BTreeMap::<String, usize>::new();
        let err = doc
            .inspect_ops(&VersionVector::default(), &doc.oplog_vv(), |op| {
                *seen.entry(op.container.to_string()).or_default() += 1;
                if matches!(op.content, InspectedOpContent::Other) {
                    return Err("foreign op");
                }
                Ok(())
            })
            .unwrap_err();
        assert_eq!(err, "foreign op");
        assert!(seen.values().sum::<usize>() >= 1);
        let _ = std::mem::size_of::<OpLog>();
    }
}
