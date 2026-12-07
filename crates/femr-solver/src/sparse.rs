//! Compressed Sparse Row (CSR) host storage and deterministic sparse FEA matrix assembly.

use std::collections::BTreeMap;

use femr_core::FemrError;
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::sparse::CsrData;

use crate::tensor_bridge::{check_float_dtype, map_numr_err};

/// Global DOF count above which static, P-Delta, and modal solvers automatically use
/// sparse CSR assembly and iterative `numr` solvers instead of dense `O(n_dof^2)` allocation.
pub const SPARSE_DOF_THRESHOLD: usize = 600;

/// Compressed Sparse Row (CSR) matrix in host `f64` storage with sorted unique column indices
/// per row.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseCsrMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Row pointer offsets of length `nrows + 1`.
    pub row_ptrs: Vec<usize>,
    /// Sorted column indices for each stored entry.
    pub col_indices: Vec<usize>,
    /// Values aligned with `col_indices`.
    pub values: Vec<f64>,
}

impl SparseCsrMatrix {
    /// Returns `[nrows, ncols]`.
    #[must_use]
    pub const fn shape(&self) -> [usize; 2] {
        [self.nrows, self.ncols]
    }

    /// Returns the number of stored entries (`nnz`).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Computes the sparse matrix-vector product `y = self * x` in `O(nnz)` time.
    pub fn spmv(&self, x: &[f64]) -> Result<Vec<f64>, FemrError> {
        if x.len() != self.ncols {
            return Err(FemrError::InvalidParameter(format!(
                "sparse spmv vector length {} does not match ncols ({})",
                x.len(),
                self.ncols
            )));
        }
        let mut y = vec![0.0_f64; self.nrows];
        for (row, y_r) in y.iter_mut().enumerate() {
            let start = self.row_ptrs[row];
            let end = self.row_ptrs[row + 1];
            let mut sum = 0.0_f64;
            for idx in start..end {
                sum += self.values[idx] * x[self.col_indices[idx]];
            }
            *y_r = sum;
        }
        Ok(y)
    }

    /// Computes the quadratic form `x^T * self * x` in `O(nnz)` time for a square matrix.
    pub fn quadratic_form(&self, x: &[f64]) -> Result<f64, FemrError> {
        if self.nrows != self.ncols {
            return Err(FemrError::InvalidParameter(format!(
                "quadratic_form requires square matrix, got {}x{}",
                self.nrows, self.ncols
            )));
        }
        if x.len() != self.nrows {
            return Err(FemrError::InvalidParameter(format!(
                "quadratic_form vector length {} does not match matrix dimension ({})",
                x.len(),
                self.nrows
            )));
        }
        let mut total = 0.0_f64;
        for (row, &xr) in x.iter().enumerate() {
            let start = self.row_ptrs[row];
            let end = self.row_ptrs[row + 1];
            let mut row_dot = 0.0_f64;
            for idx in start..end {
                row_dot += self.values[idx] * x[self.col_indices[idx]];
            }
            total += xr * row_dot;
        }
        Ok(total)
    }

    /// Extracts the main diagonal of a square CSR matrix in `O(nnz)` time.
    pub fn diagonal(&self) -> Result<Vec<f64>, FemrError> {
        if self.nrows != self.ncols {
            return Err(FemrError::InvalidParameter(format!(
                "diagonal requires square matrix, got {}x{}",
                self.nrows, self.ncols
            )));
        }
        let mut diag = vec![0.0_f64; self.nrows];
        for (row, d_r) in diag.iter_mut().enumerate() {
            let start = self.row_ptrs[row];
            let end = self.row_ptrs[row + 1];
            if let Ok(rel_idx) = self.col_indices[start..end].binary_search(&row) {
                *d_r = self.values[start + rel_idx];
            }
        }
        Ok(diag)
    }

    /// Extracts a sparse submatrix without dense allocation.
    ///
    /// `row_indices` lists source row indices in the desired output row order.
    /// `col_map` maps each source column index to `Some(out_col)` (strictly increasing with
    /// source column index) or `None` if excluded.
    pub fn extract_submatrix(
        &self,
        row_indices: &[usize],
        col_map: &[Option<usize>],
        n_out_cols: usize,
    ) -> Result<Self, FemrError> {
        if col_map.len() != self.ncols {
            return Err(FemrError::InvalidParameter(format!(
                "column map length {} does not match ncols ({})",
                col_map.len(),
                self.ncols
            )));
        }
        let n_out_rows = row_indices.len();
        let mut row_ptrs = Vec::with_capacity(n_out_rows + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        row_ptrs.push(0);

        for &src_row in row_indices {
            if src_row >= self.nrows {
                return Err(FemrError::InvalidParameter(format!(
                    "row index {src_row} out of bounds (nrows = {})",
                    self.nrows
                )));
            }
            let start = self.row_ptrs[src_row];
            let end = self.row_ptrs[src_row + 1];
            for idx in start..end {
                let src_col = self.col_indices[idx];
                if let Some(dst_col) = col_map[src_col] {
                    col_indices.push(dst_col);
                    values.push(self.values[idx]);
                }
            }
            row_ptrs.push(col_indices.len());
        }

        Ok(Self {
            nrows: n_out_rows,
            ncols: n_out_cols,
            row_ptrs,
            col_indices,
            values,
        })
    }

    /// Computes `self + other` in CSR format in `O(nnz_self + nnz_other)` time.
    pub fn add(&self, other: &Self) -> Result<Self, FemrError> {
        if self.nrows != other.nrows || self.ncols != other.ncols {
            return Err(FemrError::InvalidParameter(format!(
                "sparse addition shape mismatch: {}x{} vs {}x{}",
                self.nrows, self.ncols, other.nrows, other.ncols
            )));
        }
        let mut row_ptrs = Vec::with_capacity(self.nrows + 1);
        let mut col_indices = Vec::with_capacity(self.nnz().max(other.nnz()));
        let mut values = Vec::with_capacity(self.nnz().max(other.nnz()));
        row_ptrs.push(0);

        for row in 0..self.nrows {
            let mut i = self.row_ptrs[row];
            let end_a = self.row_ptrs[row + 1];
            let mut j = other.row_ptrs[row];
            let end_b = other.row_ptrs[row + 1];

            while i < end_a && j < end_b {
                let ca = self.col_indices[i];
                let cb = other.col_indices[j];
                if ca < cb {
                    col_indices.push(ca);
                    values.push(self.values[i]);
                    i += 1;
                } else if cb < ca {
                    col_indices.push(cb);
                    values.push(other.values[j]);
                    j += 1;
                } else {
                    let sum = self.values[i] + other.values[j];
                    col_indices.push(ca);
                    values.push(sum);
                    i += 1;
                    j += 1;
                }
            }
            while i < end_a {
                col_indices.push(self.col_indices[i]);
                values.push(self.values[i]);
                i += 1;
            }
            while j < end_b {
                col_indices.push(other.col_indices[j]);
                values.push(other.values[j]);
                j += 1;
            }
            row_ptrs.push(col_indices.len());
        }

        Ok(Self {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptrs,
            col_indices,
            values,
        })
    }

    /// Returns the symmetrically scaled matrix `diag(scale) * self * diag(scale)` in `O(nnz)` time.
    pub fn symmetric_scale(&self, scale: &[f64]) -> Result<Self, FemrError> {
        if self.nrows != self.ncols {
            return Err(FemrError::InvalidParameter(format!(
                "symmetric_scale requires square matrix, got {}x{}",
                self.nrows, self.ncols
            )));
        }
        if scale.len() != self.nrows {
            return Err(FemrError::InvalidParameter(format!(
                "scale vector length {} does not match matrix dimension ({})",
                scale.len(),
                self.nrows
            )));
        }
        let mut values = Vec::with_capacity(self.values.len());
        for (row, &s_r) in scale.iter().enumerate() {
            let start = self.row_ptrs[row];
            let end = self.row_ptrs[row + 1];
            for idx in start..end {
                let col = self.col_indices[idx];
                values.push(self.values[idx] * s_r * scale[col]);
            }
        }
        Ok(Self {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptrs: self.row_ptrs.clone(),
            col_indices: self.col_indices.clone(),
            values,
        })
    }

    /// Uploads this host CSR matrix into a `numr::sparse::CsrData<R>` on `device` using `dtype`.
    pub fn to_numr_csr<R: Runtime<DType = DType>>(
        &self,
        dtype: DType,
        device: &R::Device,
    ) -> Result<CsrData<R>, FemrError> {
        check_float_dtype::<R>(dtype)?;
        let mut row_ptrs_i64 = Vec::with_capacity(self.row_ptrs.len());
        for &rp in &self.row_ptrs {
            let val = i64::try_from(rp).map_err(|_| {
                FemrError::InvalidParameter(format!("CSR row pointer {rp} exceeds i64::MAX"))
            })?;
            row_ptrs_i64.push(val);
        }
        let mut col_indices_i64 = Vec::with_capacity(self.col_indices.len());
        for &ci in &self.col_indices {
            let val = i64::try_from(ci).map_err(|_| {
                FemrError::InvalidParameter(format!("CSR column index {ci} exceeds i64::MAX"))
            })?;
            col_indices_i64.push(val);
        }

        match dtype {
            DType::F64 => CsrData::<R>::from_slices(
                &row_ptrs_i64,
                &col_indices_i64,
                &self.values,
                [self.nrows, self.ncols],
                device,
            )
            .map_err(map_numr_err),
            DType::F32 => {
                let f32_vals: Vec<f32> = self.values.iter().map(|&v| v as f32).collect();
                CsrData::<R>::from_slices(
                    &row_ptrs_i64,
                    &col_indices_i64,
                    &f32_vals,
                    [self.nrows, self.ncols],
                    device,
                )
                .map_err(map_numr_err)
            }
            other => Err(FemrError::InvalidParameter(format!(
                "unsupported solver dtype {other:?}"
            ))),
        }
    }
}

/// Deterministic `BTreeMap`-backed CSR builder for element scatter assembly.
pub(crate) struct CsrBuilder {
    nrows: usize,
    ncols: usize,
    rows: Vec<BTreeMap<usize, f64>>,
}

impl CsrBuilder {
    pub(crate) fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            rows: (0..nrows).map(|_| BTreeMap::new()).collect(),
        }
    }

    pub(crate) fn add_entry(&mut self, row: usize, col: usize, val: f64) {
        if val != 0.0 {
            *self.rows[row].entry(col).or_insert(0.0) += val;
        }
    }

    pub(crate) fn scatter_element<const N: usize>(
        &mut self,
        dofs: &[usize; N],
        elem: &[[f64; N]; N],
    ) {
        for (i, &gi) in dofs.iter().enumerate() {
            let row_map = &mut self.rows[gi];
            for (j, &gj) in dofs.iter().enumerate() {
                let v = elem[i][j];
                if v != 0.0 {
                    *row_map.entry(gj).or_insert(0.0) += v;
                }
            }
        }
    }

    pub(crate) fn build(self) -> SparseCsrMatrix {
        let mut row_ptrs = Vec::with_capacity(self.nrows + 1);
        let nnz_est: usize = self.rows.iter().map(BTreeMap::len).sum();
        let mut col_indices = Vec::with_capacity(nnz_est);
        let mut values = Vec::with_capacity(nnz_est);
        row_ptrs.push(0);

        for row_map in self.rows {
            for (c, v) in row_map {
                col_indices.push(c);
                values.push(v);
            }
            row_ptrs.push(col_indices.len());
        }

        SparseCsrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptrs,
            col_indices,
            values,
        }
    }
}

#[cfg(test)]
mod tests {
    use femr_core::{
        BeamSection, DofMask, Element, ElementId, ElementKind, FemrError, Material, MaterialId,
        Node, NodeId, Section, SectionId, StructuralModel,
    };
    use numr::dtype::DType;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};
    use numr::sparse::SparseStorage;

    use crate::assembly::{
        GlobalDofMap, MassFormulation, assemble_mass, assemble_mass_csr, assemble_mass_csr_numr,
        assemble_stiffness, assemble_stiffness_csr, assemble_stiffness_csr_numr,
    };

    #[test]
    fn csr_assembly_matches_dense_and_uploads_to_numr() -> Result<(), FemrError> {
        let mut model = StructuralModel::new();
        model.add_material(Material::steel_s355(MaterialId(1)))?;
        model.add_section(Section::beam(
            SectionId(1),
            "Rect",
            BeamSection::rectangular(0.2, 0.3)?,
        )?)?;
        model.add_node(Node::with_restraint(
            NodeId(1),
            [0.0, 0.0, 0.0],
            DofMask::fixed(),
        ))?;
        model.add_node(Node::new(NodeId(2), [2.0, 0.0, 0.0]))?;
        model.add_node(Node::new(NodeId(3), [4.0, 0.0, 0.0]))?;
        model.add_element(Element::new(
            ElementId(1),
            ElementKind::Beam2 {
                nodes: [NodeId(1), NodeId(2)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;
        model.add_element(Element::new(
            ElementId(2),
            ElementKind::Beam2 {
                nodes: [NodeId(2), NodeId(3)],
                section: SectionId(1),
                material: MaterialId(1),
                ref_vector: None,
                timoshenko: false,
            },
        ))?;

        let dof_map = GlobalDofMap::from_model(&model)?;
        let n = dof_map.n_dof();

        let k_dense = assemble_stiffness(&model, &dof_map)?;
        let k_csr = assemble_stiffness_csr(&model, &dof_map)?;
        let m_dense = assemble_mass(&model, &dof_map, MassFormulation::Consistent)?;
        let m_csr = assemble_mass_csr(&model, &dof_map, MassFormulation::Consistent)?;

        let x: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.1).collect();
        let kx_csr = k_csr.spmv(&x)?;
        let mx_csr = m_csr.spmv(&x)?;
        for r in 0..n {
            let mut kx_d = 0.0;
            let mut mx_d = 0.0;
            for c in 0..n {
                kx_d += k_dense[r * n + c] * x[c];
                mx_d += m_dense[r * n + c] * x[c];
            }
            assert!((kx_csr[r] - kx_d).abs() <= 1e-10 * kx_d.abs().max(1.0));
            assert!((mx_csr[r] - mx_d).abs() <= 1e-10 * mx_d.abs().max(1.0));
        }

        let qf = m_csr.quadratic_form(&x)?;
        let qf_ref: f64 = x.iter().zip(mx_csr.iter()).map(|(&a, &b)| a * b).sum();
        assert!((qf - qf_ref).abs() <= 1e-12 * qf_ref.abs().max(1.0));

        let kk_csr = k_csr.add(&k_csr)?;
        let kkx = kk_csr.spmv(&x)?;
        for r in 0..n {
            let expected = 2.0 * kx_csr[r];
            assert!((kkx[r] - expected).abs() <= 1e-12 * expected.abs().max(1.0));
        }

        let device = CpuDevice::new();
        let k_numr =
            assemble_stiffness_csr_numr::<CpuRuntime>(&model, &dof_map, DType::F64, &device)?;
        let m_numr = assemble_mass_csr_numr::<CpuRuntime>(
            &model,
            &dof_map,
            MassFormulation::Consistent,
            DType::F64,
            &device,
        )?;
        assert_eq!(k_numr.shape(), [n, n]);
        assert_eq!(m_numr.shape(), [n, n]);
        assert_eq!(k_numr.values().numel(), k_csr.nnz());
        assert_eq!(m_numr.values().numel(), m_csr.nnz());
        Ok(())
    }
}
