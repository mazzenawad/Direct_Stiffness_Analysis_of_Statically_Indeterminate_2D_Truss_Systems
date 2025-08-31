import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests

name_to_formula = {
    'steel': 'Fe',
    'a588 steel': 'FeCu',
    'aluminum': 'Al',
    '6061-t6 aluminum': 'AlMgSi',
    '7075-t6 aluminum': 'AlZnMgCu',
    'stainless steel': 'FeCrNi',
    'titanium': 'Ti',
    'wood': 'CHO',
    'concrete': 'CaSiO'
}

def get_mp_elastic_modulus(material_name: str, api_key: str | None = None) -> float | None:
    if not material_name:
        return None
    formula = name_to_formula.get(material_name.lower())
    if not formula:
        return None
    key = api_key or os.getenv("MP_API_KEY")
    if not key:
        return None
    r = requests.get(
        "https://api.materialsproject.org/v2/materials/summary",
        params={"formula": formula, "fields": "material_id,formula_pretty,elasticity"},
        headers={"X-API-Key": key},
        timeout=20
    )
    r.raise_for_status()
    data = r.json().get("data", [])
    if not data:
        return None
    elastic = data[0].get("elasticity") or {}
    E = elastic.get("E_VRH")
    if isinstance(E, dict):
        E = E.get("value") or E.get("avg")
    if E is None:
        K = elastic.get("K_VRH")
        G = elastic.get("G_VRH")
        if K is not None and G is not None:
            E = 9.0 * K * G / (3.0 * K + G)
    if E is None:
        return None
    return float(E) * 1e9

class Truss2D:
    def __init__(self, nodes, bars, E=None, A=1.0, material=None, mp_api_key=None):
        self.nodes = np.array(nodes, dtype=float)
        self.bars  = np.array(bars, dtype=int)
        self.material = material
        self.E = float(E) if E is not None else None
        if self.E is None and material is not None:
            fetched = get_mp_elastic_modulus(material, mp_api_key)
            self.E = float(fetched) if fetched is not None else None
        if self.E is None:
            raise ValueError("E is not set and could not be fetched; provide E or a valid material+MP_API_KEY.")
        self.A = float(A)
        self.ndof = 2 * self.nodes.shape[0]
        self.P = np.zeros((self.nodes.shape[0], 2), dtype=float)
        self.dof_free_mask = np.ones_like(self.P, dtype=bool)
        self.u_known = np.zeros((self.nodes.shape[0], 2), dtype=float)
        self.u = None
        self.reactions = None
        self.member_forces = None

    def _bar_length_cos_sin(self):
        d = self.nodes[self.bars[:,1], :] - self.nodes[self.bars[:,0], :]
        L = np.sqrt((d**2).sum(axis=1))
        c = d[:,0] / L
        s = d[:,1] / L
        return L, c, s

    def _element_k_global(self, L, c, s):
        k11 = np.stack([ c*c,  c*s, -c*c, -c*s], axis=-1)
        k21 = np.stack([ c*s,  s*s, -c*s, -s*s], axis=-1)
        k31 = np.stack([-c*c, -c*s,  c*c,  c*s], axis=-1)
        k41 = np.stack([-c*s, -s*s,  c*s,  s*s], axis=-1)
        k_block = np.stack([k11, k21, k31, k41], axis=1)
        scale = (self.E * self.A / L)[:, None, None]
        return scale * k_block

    def assemble_K(self):
        n = self.nodes.shape[0]
        K = np.zeros((2*n, 2*n), dtype=float)
        L, c, s = self._bar_length_cos_sin()
        kg = self._element_k_global(L, c, s)
        for e, (i, j) in enumerate(self.bars):
            dofs = np.array([2*i, 2*i+1, 2*j, 2*j+1], dtype=int)
            K[np.ix_(dofs, dofs)] += kg[e]
        return K

    def solve(self):
        n = self.nodes.shape[0]
        K = self.assemble_K()
        restrained = np.where(~self.dof_free_mask.flatten())[0]
        free = np.where(self.dof_free_mask.flatten())[0]
        P_flat = self.P.flatten()
        u_known_flat = self.u_known.flatten()
        Kff = K[np.ix_(free, free)]
        Kfr = K[np.ix_(free, restrained)]
        Krf = K[np.ix_(restrained, free)]
        Krr = K[np.ix_(restrained, restrained)]
        Pf = P_flat[free]
        ur = u_known_flat[restrained]
        rhs = Pf - Kfr @ ur
        uf = np.linalg.solve(Kff, rhs)
        u_full = np.zeros(self.ndof, dtype=float)
        u_full[free] = uf
        u_full[restrained] = ur
        Pr = P_flat[restrained]
        Rr = Krf @ uf + Krr @ ur - Pr
        self.u = u_full.reshape(n, 2)
        self.reactions = np.zeros_like(self.P)
        self.reactions.flatten()[restrained] = Rr
        self.member_forces = self._compute_member_forces()

    def _compute_member_forces(self):
        if self.u is None:
            raise RuntimeError("Solve first")
        L, c, s = self._bar_length_cos_sin()
        ue = np.column_stack([
            self.u[self.bars[:,0], 0], self.u[self.bars[:,0], 1],
            self.u[self.bars[:,1], 0], self.u[self.bars[:,1], 1]
        ])
        B = np.column_stack([-c, -s, c, s])
        axial_strain_component = (B * ue).sum(axis=1)
        N = (self.E * self.A / L) * axial_strain_component
        return N

    def set_point_load(self, node_index, fx=0.0, fy=0.0):
        self.P[node_index, 0] += fx
        self.P[node_index, 1] += fy

    def fix_node(self, node_index, fix_x=True, fix_y=True, ux=0.0, uy=0.0):
        if fix_x:
            self.dof_free_mask[node_index, 0] = False
            self.u_known[node_index, 0] = ux
        if fix_y:
            self.dof_free_mask[node_index, 1] = False
            self.u_known[node_index, 1] = uy

    def export_results(self, basename="truss_results"):
        if self.u is None or self.reactions is None or self.member_forces is None:
            raise RuntimeError("No results")
        df_u = pd.DataFrame(self.u, columns=["ux", "uy"])
        df_u.index.name = "node"
        df_u.to_csv(f"{basename}_displacements.csv", float_format="%.6e")
        df_R = pd.DataFrame(self.reactions, columns=["Rx", "Ry"])
        df_R.index.name = "node"
        df_R.to_csv(f"{basename}_reactions.csv", float_format="%.6e")
        df_N = pd.DataFrame({"i": self.bars[:,0], "j": self.bars[:,1], "N": self.member_forces})
        df_N.index.name = "member"
        df_N.to_csv(f"{basename}_member_forces.csv", float_format="%.6e")
        return df_u, df_R, df_N

    def plot(self, scale=1.0, show=True):
        if self.u is None:
            raise RuntimeError("Solve first")
        nodes_def = self.nodes + scale * self.u
        for (i, j) in self.bars:
            xi, yi = self.nodes[i]
            xj, yj = self.nodes[j]
            plt.plot([xi, xj], [yi, yj], linestyle='--', linewidth=1)
        for (i, j) in self.bars:
            xi, yi = nodes_def[i]
            xj, yj = nodes_def[j]
            plt.plot([xi, xj], [yi, yj], linewidth=2)
        plt.axis("equal")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.title("Truss: undeformed vs deformed")
        if show:
            plt.show()

if __name__ == "__main__":
    A = 0.111
    nodes = [
        [0,120],[120,120],[240,120],[360,120],
        [0,0],[120,0],[240,0],[360,0]
    ]
    bars = [
        [0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],
        [5,1],[6,2],[7,3],
        [0,5],[4,1],[1,6],[5,2],[2,7],[6,3]
    ]
    material = "steel"
    tr = Truss2D(nodes, bars, E=None, A=A, material=material, mp_api_key=None)
    tr.set_point_load(7, fy=-10.0)
    tr.fix_node(0, True, True, 0.0, 0.0)
    tr.fix_node(4, True, True, 0.0, 0.0)
    tr.solve()
    print("Member axial forces:"); print(tr.member_forces[:, None])
    print("Reactions:"); print(tr.reactions)
    print("Displacements:"); print(tr.u)
    tr.export_results(basename="truss_output")
    tr.plot(scale=1.0)

