//! Build `hnsw_rs` graphs in memory for serialization. After building, the graph
//! topology is extracted into [`CompactHnswGraph`] via public iterators — no
//! `file_dump` needed.
//!
//! Distance during graph construction uses `anndists::DistL2` / `DistDot` with the crates'
//! `stdsimd` feature (portable SIMD `f32`), not the scalar `f64` path used by `DistCosine`.
//! Cosine-indexed fields pass L2-normalized vectors and [`DistDot`] so indexing matches the
//! `f32` search path in [`crate::vector::io`].

use hnsw_rs::prelude::*;
use rayon::current_num_threads;

use crate::schema::{VectorDistance, VectorOptions};
use crate::vector::io::CompactHnswGraph;
use crate::TantivyError;

pub(crate) const HNSW_DUMP_MAX_LAYER: usize = 16;

fn flat_rows_as_insert_slices(flat: &[f32], n: usize, dim: usize) -> Vec<(&[f32], usize)> {
    (0..n)
        .map(|doc| {
            let start = doc * dim;
            (&flat[start..start + dim], doc)
        })
        .collect()
}

fn parallel_insert_worthwhile(n: usize) -> bool {
    const MIN_DOCS_PER_RAYON_THREAD: usize = 1000;
    let threads = current_num_threads().max(1);
    n >= threads.saturating_mul(MIN_DOCS_PER_RAYON_THREAD)
}

/// Build HNSW with `hnsw_rs`, then extract the compact graph topology.
pub(crate) fn extract_compact_graph(
    options: &VectorOptions,
    max_doc: crate::DocId,
    flat: &[f32],
) -> crate::Result<CompactHnswGraph> {
    let dim = options.dimension;
    let n = max_doc as usize;
    if n == 0 {
        return Ok(CompactHnswGraph::new(0, 0, 0, Vec::new()));
    }
    if flat.len() != n * dim {
        return Err(TantivyError::InternalError(format!(
            "flat buffer len {} expected {}",
            flat.len(),
            n * dim
        )));
    }

    let max_layer = HNSW_DUMP_MAX_LAYER;
    let max_elements = n.max(1);
    let insert_slices_opt = if parallel_insert_worthwhile(n) {
        Some(flat_rows_as_insert_slices(flat, n, dim))
    } else {
        None
    };

    match options.distance {
        VectorDistance::Euclidean => {
            let h = build_hnsw::<DistL2>(
                options,
                max_elements,
                max_layer,
                n,
                dim,
                flat,
                &insert_slices_opt,
                DistL2 {},
            );
            graph_from_hnsw(&h, n)
        }
        VectorDistance::Cosine | VectorDistance::DotProduct => {
            let h = build_hnsw::<DistDot>(
                options,
                max_elements,
                max_layer,
                n,
                dim,
                flat,
                &insert_slices_opt,
                DistDot {},
            );
            graph_from_hnsw(&h, n)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_hnsw<'a, D: Distance<f32> + Send + Sync>(
    options: &VectorOptions,
    max_elements: usize,
    max_layer: usize,
    n: usize,
    dim: usize,
    flat: &'a [f32],
    insert_slices_opt: &Option<Vec<(&'a [f32], usize)>>,
    dist: D,
) -> Hnsw<'a, f32, D> {
    let mut h = Hnsw::<f32, D>::new(
        options.max_nb_connection,
        max_elements,
        max_layer,
        options.ef_construction,
        dist,
    );
    // Leave `keep_pruned` off (the hnsw_rs default). Refilling neighbor lists with
    // candidates the diversity heuristic rejected crowds out long-range links, and
    // hnsw_rs drops the farthest neighbor on overflow, so clustered data loses them.
    if n > 0 {
        if let Some(ref slices) = insert_slices_opt {
            h.parallel_insert_slice(slices);
        } else {
            for doc in 0..n {
                let start = doc * dim;
                h.insert((&flat[start..start + dim], doc));
            }
        }
    }
    h.set_searching_mode(true);
    h
}

/// Walk the built `Hnsw` via its public iterators and extract a [`CompactHnswGraph`].
fn graph_from_hnsw<D: Distance<f32> + Send + Sync>(
    hnsw: &Hnsw<'_, f32, D>,
    n: usize,
) -> crate::Result<CompactHnswGraph> {
    let pi = hnsw.get_point_indexation();
    // Pre-allocate adjacency: one entry per doc id.
    let mut adjacency: Vec<Vec<Vec<u32>>> = vec![Vec::new(); n];

    // Find entry point (a point at the highest layer).
    let mut entry_point: u32 = 0;
    let mut entry_layer: u8 = 0;

    // `hnsw_rs` files each point under its top layer, and `get_layer_iterator(0)`
    // yields only points that live on layer 0 alone. Walk every point so the
    // upper-layer points (and the entry point) keep their neighborhoods.
    for point in pi {
        let origin_id = point.get_origin_id();
        if origin_id >= n {
            continue;
        }
        let pid = point.get_point_id();
        let point_layer = pid.0;

        if point_layer >= entry_layer {
            entry_layer = point_layer;
            entry_point = origin_id as u32;
        }

        let neighborhoods = point.get_neighborhood_id();
        let num_layers = (point_layer as usize + 1).min(neighborhoods.len());
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let neighbor_ids: Vec<u32> = neighborhoods
                .get(l)
                .map(|nbrs| nbrs.iter().map(|nb| nb.d_id as u32).collect())
                .unwrap_or_default();
            layers.push(neighbor_ids);
        }
        adjacency[origin_id] = layers;
    }

    // Points that were never visited (shouldn't happen, but be safe) get an empty
    // single-layer entry so graph.neighbors(id, 0) returns &[].
    for adj in &mut adjacency {
        if adj.is_empty() {
            adj.push(Vec::new());
        }
    }

    Ok(CompactHnswGraph::new(
        entry_point,
        entry_layer,
        n as u32,
        adjacency,
    ))
}

#[cfg(test)]
mod tests {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashSet};

    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::*;
    use crate::vector::io::l2_normalize;

    const DIM: usize = 16;

    /// Unit vectors drawn tightly around a few random centers: the shape that
    /// embeddings of similar documents have, and where HNSW needs long links.
    fn clustered(n: usize, clusters: usize, seed: u64) -> Vec<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let centers: Vec<Vec<f32>> = (0..clusters)
            .map(|_| (0..DIM).map(|_| rng.random_range(-1.0..1.0)).collect())
            .collect();
        let mut flat = Vec::with_capacity(n * DIM);
        for i in 0..n {
            let mut v: Vec<f32> = centers[i % clusters]
                .iter()
                .map(|c| c + rng.random_range(-0.05..0.05))
                .collect();
            l2_normalize(&mut v);
            flat.extend_from_slice(&v);
        }
        flat
    }

    fn row(flat: &[f32], id: u32) -> &[f32] {
        &flat[id as usize * DIM..(id as usize + 1) * DIM]
    }

    fn dist(a: &[f32], b: &[f32]) -> f32 {
        1.0 - a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
    }

    #[derive(PartialEq)]
    struct D(f32, u32);
    impl Eq for D {}
    impl PartialOrd for D {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for D {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&o.0).then(self.1.cmp(&o.1))
        }
    }

    /// Textbook HNSW search on exact float distances, so the test measures the
    /// graph alone rather than quantization or the production search loop.
    fn reference_search(
        g: &CompactHnswGraph,
        flat: &[f32],
        q: &[f32],
        k: usize,
        ef: usize,
    ) -> Vec<u32> {
        let mut cur = g.entry_point;
        let mut cur_d = dist(q, row(flat, cur));
        for layer in (1..=g.entry_layer as usize).rev() {
            let mut improved = true;
            while improved {
                improved = false;
                for nb in g.neighbors(cur, layer) {
                    let d = dist(q, row(flat, nb));
                    if d < cur_d {
                        (cur, cur_d, improved) = (nb, d, true);
                    }
                }
            }
        }
        let mut seen = HashSet::from([cur]);
        let mut cands = BinaryHeap::from([Reverse(D(cur_d, cur))]);
        let mut best = BinaryHeap::from([D(cur_d, cur)]);
        while let Some(Reverse(D(d, id))) = cands.pop() {
            if best.len() >= ef && d > best.peek().unwrap().0 {
                break;
            }
            for nb in g.neighbors(id, 0) {
                if seen.insert(nb) {
                    let nd = dist(q, row(flat, nb));
                    if best.len() < ef || nd < best.peek().unwrap().0 {
                        cands.push(Reverse(D(nd, nb)));
                        best.push(D(nd, nb));
                        if best.len() > ef {
                            best.pop();
                        }
                    }
                }
            }
        }
        let mut out = best.into_sorted_vec();
        out.truncate(k);
        out.into_iter().map(|D(_, id)| id).collect()
    }

    fn cosine_options() -> VectorOptions {
        VectorOptions::new(DIM).set_distance(VectorDistance::Cosine)
    }

    #[test]
    fn graph_keeps_upper_layer_points_and_entry_layer() {
        let n = 3000;
        let flat = clustered(n, 30, 1);
        let g = extract_compact_graph(&cosine_options(), n as u32, &flat).unwrap();
        // With M=16 about 1 point in 16 lives above layer 0, so the graph has upper layers.
        assert!(g.entry_layer > 0, "entry point must sit on the top layer");
        assert!(g.neighbors(g.entry_point, g.entry_layer as usize).count() > 0);
        let isolated = (0..n as u32)
            .filter(|&id| g.neighbors(id, 0).count() == 0)
            .count();
        assert_eq!(isolated, 0, "every point needs layer-0 edges");
    }

    #[test]
    fn graph_recall_on_clustered_vectors() {
        let (n, nq, k) = (4000usize, 50usize, 10usize);
        let flat = clustered(n + nq, 40, 2);
        let (docs, queries) = flat.split_at(n * DIM);
        let g = extract_compact_graph(&cosine_options(), n as u32, docs).unwrap();
        let mut hits = 0;
        for q in queries.chunks_exact(DIM) {
            let mut exact: Vec<D> = (0..n as u32)
                .map(|id| D(dist(q, row(docs, id)), id))
                .collect();
            exact.sort();
            let truth: HashSet<u32> = exact[..k].iter().map(|d| d.1).collect();
            hits += reference_search(&g, docs, q, k, 64)
                .iter()
                .filter(|id| truth.contains(id))
                .count();
        }
        let recall = hits as f64 / (nq * k) as f64;
        assert!(recall >= 0.95, "recall@{k} at ef=64 is {recall:.3}");
    }
}
