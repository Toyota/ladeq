# Copyright 2014-2021 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#
# Modified for LADeQ from PySCF's pyscf/ci/cisd.py, with integral
# contraction helpers adapted from pyscf/cc/ccsd.py. The benchmark solver
# uses adjusted convergence settings and a LADeQ driver. See LICENSE and NOTICE.

"""
Solve CISD equation  H C = C e  where e = E_HF + E_CORR
"""

import numpy

# from pyscf import gto
from pyscf import lib
from pyscf.lib import logger

from pyscf.cc import ccsd
from pyscf import __config__
from pyscf.ao2mo import _ao2mo
from pyscf.mp.mp2 import _mo_without_core

BLKMIN = getattr(__config__, "ci_cisd_blkmin", 4)


def kernel(myci, eris, ci0=None, max_cycle=50, tol=1e-8, verbose=logger.INFO):
    """
    Run CISD calculation.

    Args:
        myci : CISD (inheriting) object
        eris : ccsd._ChemistsERIs (inheriting) object (poss diff for df)
            Contains the various (pq|rs) integrals needed.

    Kwargs:
        ci0 : (List of) numpy array(s) (if None it will set)
            Initial guess for CISD coeffs.
        max_cycle : integer
            Maximum number of iterations to converge to CISD solution.
            If not converged before, calculation stops without having
            converged.
        tol : float
            Convergence tolerance.
        verbose : integer
            Level of output (roughly: the higher, the more output).

    Returns:
        conv : bool
            Is it converged?
        ecisd : List of floats or float
            The lowest :attr:`myci.nroots` eigenvalues.
        ci : List of 1D arrays or 1D array
            The lowest :attr:`myci.nroots` eigenvectors.
    """
    log = logger.new_logger(myci, verbose)
    diag = myci.make_diagonal(eris)
    # Note that ehf is not the HF energy (see `make_diagonal`).
    ehf = diag[0]
    diag -= ehf

    if ci0 is None:
        ci0 = myci.get_init_guess(eris=eris, nroots=myci.nroots, diag=diag)[1]

    def op(xs):
        return [myci.contract(x, eris) for x in xs]

    def precond(x, e, *args):
        diagd = diag - (e - myci.level_shift)
        diagd[abs(diagd) < 1e-8] = 1e-8
        return x / diagd

    if myci._dot is not None:
        nmo = myci.nmo
        nocc = myci.nocc

        def cisd_dot(x1, x2):
            return myci._dot(x1, x2, nmo, nocc)
    else:
        cisd_dot = numpy.dot

    conv, ecisd, ci = lib.davidson_nosym1(
        op,
        ci0,
        precond,
        tol=tol,
        max_cycle=max_cycle,
        max_space=myci.max_space,
        lindep=myci.lindep,
        dot=cisd_dot,
        nroots=myci.nroots,
        verbose=log,
    )
    if myci.nroots == 1:
        conv = conv[0]
        ecisd = ecisd[0]
        ci = ci[0]
    return conv, ecisd, ci


def make_diagonal(myci, eris):
    """
    Return diagonal of CISD hamiltonian in Slater determinant basis.

    Note that a constant has been substracted of all elements.
    The first element is the HF energy (minus the
    constant), the next elements are the diagonal elements with singly
    excited determinants (<D_i^a|H|D_i^a> within the constant), then
    doubly excited determinants (<D_ij^ab|H|D_ij^ab> within the
    constant).

    Args:
        myci : CISD (inheriting) object
        eris : ccsd._ChemistsERIs (inheriting) object (poss diff for df)
            Contains the various (pq|rs) integrals needed.

    Returns:
        numpy array (size: (1, 1 + #single excitations from HF det
                               + #double excitations from HF det))
            Diagonal elements of hamiltonian matrix within a constant,
            see above.
    """
    # DO NOT use eris.mo_energy, it may differ to eris.fock.diagonal()
    mo_energy = eris.fock.diagonal()
    nmo = mo_energy.size
    jdiag = numpy.zeros((nmo, nmo))
    kdiag = numpy.zeros((nmo, nmo))
    nocc = eris.nocc
    nvir = nmo - nocc
    jdiag[:nocc, :nocc] = numpy.einsum("iijj->ij", eris.oooo)
    kdiag[:nocc, :nocc] = numpy.einsum("jiij->ij", eris.oooo)
    jdiag[:nocc, nocc:] = numpy.einsum("iijj->ij", eris.oovv)
    kdiag[:nocc, nocc:] = numpy.einsum("ijji->ij", eris.ovvo)
    if eris.vvvv is not None and len(eris.vvvv.shape) == 2:
        #:eris_vvvv = ao2mo.restore(1, eris.vvvv, nvir)
        #:jdiag1 = numpy.einsum('iijj->ij', eris_vvvv)
        diag_idx = numpy.arange(nvir)
        diag_idx = diag_idx * (diag_idx + 1) // 2 + diag_idx
        for i, ii in enumerate(diag_idx):
            jdiag[nocc + i, nocc:] = eris.vvvv[ii][diag_idx]

    jksum = (jdiag[:nocc, :nocc] * 2 - kdiag[:nocc, :nocc]).sum()
    # Note that ehf is not the HF energy.
    ehf = mo_energy[:nocc].sum() * 2 - jksum
    e_ia = lib.direct_sum("a-i->ia", mo_energy[nocc:], mo_energy[:nocc])
    e_ia -= jdiag[:nocc, nocc:] - kdiag[:nocc, nocc:]
    e1diag = ehf + e_ia
    e2diag = lib.direct_sum("ia+jb->ijab", e_ia, e_ia)
    e2diag += ehf
    e2diag += jdiag[:nocc, :nocc].reshape(nocc, nocc, 1, 1)
    e2diag -= jdiag[:nocc, nocc:].reshape(nocc, 1, 1, nvir)
    e2diag -= jdiag[:nocc, nocc:].reshape(1, nocc, nvir, 1)
    e2diag += jdiag[nocc:, nocc:].reshape(1, 1, nvir, nvir)
    return numpy.hstack((ehf, e1diag.reshape(-1), e2diag.reshape(-1)))


def contract(myci, civec, eris):
    """
    Application of CISD hamiltonian onto civec.

    Args:
        myci : CISD (inheriting) object
        civec : numpy array, same length as a CI vector.
        eris : ccsd._ChemistsERIs (inheriting) object (poss diff for df)
            Contains the various (pq|rs) integrals needed.

    Returns:
        numpy array, same length as a CI vector.
    """
    time0 = logger.process_clock(), logger.perf_counter()
    log = logger.Logger(myci.stdout, myci.verbose)
    nocc = myci.nocc
    nmo = myci.nmo
    nvir = nmo - nocc
    c0, c1, c2 = myci.cisdvec_to_amplitudes(civec, nmo, nocc, copy=False)

    t2 = myci._add_vvvv(c2, eris, t2sym="jiba")
    t2 *= 0.5  # due to t2+t2.transpose(1,0,3,2) in the end
    log.timer_debug1("vvvv", *time0)

    foo = eris.fock[:nocc, :nocc].copy()
    fov = eris.fock[:nocc, nocc:].copy()
    fvv = eris.fock[nocc:, nocc:].copy()

    t1 = fov * c0
    t1 += numpy.einsum("ib,ab->ia", c1, fvv)
    t1 -= numpy.einsum("ja,ji->ia", c1, foo)

    t2 += lib.einsum("kilj,klab->ijab", _cp(eris.oooo) * 0.5, c2)
    t2 += lib.einsum("ijac,bc->ijab", c2, fvv)
    t2 -= lib.einsum("kj,kiba->jiba", foo, c2)
    t2 += numpy.einsum("ia,jb->ijab", c1, fov)

    unit = nocc * nvir**2 + nocc**2 * nvir * 3 + 1
    max_memory = max(0, myci.max_memory - lib.current_memory()[0])
    blksize = min(nvir, max(BLKMIN, int(max_memory * 0.9e6 / 8 / unit)))
    log.debug1(
        "max_memory %d MB,  nocc,nvir = %d,%d  blksize = %d",
        max_memory,
        nocc,
        nvir,
        blksize,
    )
    for p0, p1 in lib.prange(0, nvir, blksize):
        eris_oVoV = _cp(_cp(eris.oovv[:, :, p0:p1]).transpose(0, 2, 1, 3))
        tmp = lib.einsum("kbjc,ikca->jiba", eris_oVoV, c2)
        t2[:, :, p0:p1] -= tmp * 0.5
        t2[:, :, p0:p1] -= tmp.transpose(1, 0, 2, 3)
        tmp = None

        eris_ovvo = _cp(eris.ovvo[:, p0:p1])
        t2[:, :, p0:p1] += eris_ovvo.transpose(0, 3, 1, 2) * (c0 * 0.5)
        t1 += numpy.einsum("ia,iabj->jb", c1[:, p0:p1], eris_ovvo) * 2
        t1[:, p0:p1] -= numpy.einsum("ib,iajb->ja", c1, eris_oVoV)

        ovov = -0.5 * eris_oVoV
        ovov += eris_ovvo.transpose(3, 1, 0, 2)
        eris_oVoV = None
        theta = c2[:, :, p0:p1].transpose(2, 0, 1, 3) * 2
        theta -= c2[:, :, p0:p1].transpose(2, 1, 0, 3)
        for j in range(nocc):
            t2[:, j] += lib.einsum("ckb,ckia->iab", ovov[j], theta)
        tmp = ovov = None

        t1 += numpy.einsum("aijb,ia->jb", theta, fov[:, p0:p1])

        eris_ovoo = _cp(eris.ovoo[:, p0:p1])
        t1 -= lib.einsum("bjka,jbki->ia", theta, eris_ovoo)
        t2[:, :, p0:p1] -= lib.einsum("jbik,ka->jiba", eris_ovoo.conj(), c1)
        eris_ovoo = None

        eris_ovvv = eris.get_ovvv(slice(None), slice(p0, p1)).conj()
        t1 += lib.einsum("cjib,jcba->ia", theta, eris_ovvv)
        t2[:, :, p0:p1] += lib.einsum("iacb,jc->ijab", eris_ovvv, c1)
        tmp = eris_ovvv = None

    #:t2 + t2.transpose(1,0,3,2)
    for i in range(nocc):
        if i > 0:
            t2[i, :i] += t2[:i, i].transpose(0, 2, 1)
            t2[:i, i] = t2[i, :i].transpose(0, 2, 1)
        t2[i, i] = t2[i, i] + t2[i, i].T

    t0 = numpy.einsum("ia,ia->", fov, c1) * 2
    t0 += numpy.einsum("iabj,ijab->", eris.ovvo, c2) * 2
    t0 -= numpy.einsum("iabj,jiab->", eris.ovvo, c2)
    cinew = myci.amplitudes_to_cisdvec(t0, t1, t2)
    return cinew


def amplitudes_to_cisdvec(c0, c1, c2):
    return numpy.hstack((c0, c1.ravel(), c2.ravel()))


def cisdvec_to_amplitudes(civec, nmo, nocc, copy=True):
    nvir = nmo - nocc
    c0 = civec[0]
    cp = lambda x: (x.copy() if copy else x)
    c1 = cp(civec[1 : nocc * nvir + 1].reshape(nocc, nvir))
    c2 = cp(civec[nocc * nvir + 1 :].reshape(nocc, nocc, nvir, nvir))
    return c0, c1, c2


def dot(v1, v2, nmo, nocc):
    nvir = nmo - nocc
    hijab = v2[1 + nocc * nvir :].reshape(nocc, nocc, nvir, nvir)
    cijab = v1[1 + nocc * nvir :].reshape(nocc, nocc, nvir, nvir)
    val = numpy.dot(v1, v2) * 2 - v1[0] * v2[0]
    val -= numpy.einsum("jiab,ijab->", cijab, hijab)
    return val


def _add_vvvv(mycc, t1, t2, eris, out=None, with_ovvv=None, t2sym=None):
    """t2sym: whether t2 has the symmetry t2[ijab]==t2[jiba] or
    t2[ijab]==-t2[jiab] or t2[ijab]==-t2[jiba]
    """
    # TODO: Guess the symmetry of t2 amplitudes
    # if t2sym is None:
    #    if t2.shape[0] != t2.shape[1]:
    #        t2sym = ''
    #    elif abs(t2-t2.transpose(1,0,3,2)).max() < 1e-12:
    #        t2sym = 'jiba'
    #    elif abs(t2+t2.transpose(1,0,2,3)).max() < 1e-12:
    #        t2sym = '-jiab'
    #    elif abs(t2+t2.transpose(1,0,3,2)).max() < 1e-12:
    #        t2sym = '-jiba'

    if t2sym in ("jiba", "-jiba", "-jiab"):
        Ht2tril = _add_vvvv_tril(mycc, t1, t2, eris, with_ovvv=with_ovvv)
        nocc, nvir = t2.shape[1:3]
        Ht2 = _unpack_t2_tril(Ht2tril, nocc, nvir, out, t2sym)
    else:
        raise NotImplementedError("t2sym=%s" % t2sym)
    return Ht2


def _unpack_t2_tril(t2tril, nocc, nvir, out=None, t2sym="jiba"):
    t2 = numpy.ndarray((nocc, nocc, nvir, nvir), dtype=t2tril.dtype, buffer=out)
    idx, idy = numpy.tril_indices(nocc)
    if t2sym == "jiba":
        t2[idy, idx] = t2tril.transpose(0, 2, 1)
        t2[idx, idy] = t2tril
    elif t2sym == "-jiba":
        t2[idy, idx] = -t2tril.transpose(0, 2, 1)
        t2[idx, idy] = t2tril
    elif t2sym == "-jiab":
        t2[idy, idx] = -t2tril
        t2[idx, idy] = t2tril
        t2[numpy.diag_indices(nocc)] = 0
    return t2


def _add_vvvv_tril(mycc, t1, t2, eris, out=None, with_ovvv=None):
    """Ht2 = numpy.einsum('ijcd,acdb->ijab', t2, vvvv)
    Using symmetry t2[ijab] = t2[jiba] and Ht2[ijab] = Ht2[jiba], compute the
    lower triangular part of  Ht2
    """
    time0 = logger.process_clock(), logger.perf_counter()
    log = logger.Logger(mycc.stdout, mycc.verbose)
    if with_ovvv is None:
        with_ovvv = mycc.direct
    nocc, nvir = t2.shape[1:3]
    nocc2 = nocc * (nocc + 1) // 2
    if t1 is None:
        tau = t2[numpy.tril_indices(nocc)]
    else:
        tau = numpy.empty((nocc2, nvir, nvir), dtype=t2.dtype)
        p1 = 0
        for i in range(nocc):
            p0, p1 = p1, p1 + i + 1
            tau[p0:p1] = numpy.einsum("a,jb->jab", t1[i], t1[: i + 1])
            tau[p0:p1] += t2[i, : i + 1]

    if mycc.direct:  # AO-direct CCSD
        mo = getattr(eris, "mo_coeff", None)
        if mo is None:  # If eris does not have the attribute mo_coeff
            mo = _mo_without_core(mycc, mycc.mo_coeff)
        nao, nmo = mo.shape
        aos = numpy.asarray(mo[:, nocc:].T, order="F")
        tau = _ao2mo.nr_e2(
            tau.reshape(nocc2, nvir**2), aos, (0, nao, 0, nao), "s1", "s1"
        )
        tau = tau.reshape(nocc2, nao, nao)
        time0 = log.timer_debug1("vvvv-tau", *time0)

        buf = eris._contract_vvvv_t2(mycc, tau, mycc.direct, out, log)
        buf = buf.reshape(nocc2, nao, nao)
        Ht2tril = _ao2mo.nr_e2(buf, mo.conj(), (nocc, nmo, nocc, nmo), "s1", "s1")
        Ht2tril = Ht2tril.reshape(nocc2, nvir, nvir)

        if with_ovvv:
            #: tmp = numpy.einsum('ijcd,ka,kdcb->ijba', tau, t1, eris.ovvv)
            #: t2new -= tmp + tmp.transpose(1,0,3,2)
            tmp = _ao2mo.nr_e2(buf, mo.conj(), (nocc, nmo, 0, nocc), "s1", "s1")
            Ht2tril -= lib.ddot(tmp.reshape(nocc2 * nvir, nocc), t1).reshape(
                nocc2, nvir, nvir
            )
            tmp = _ao2mo.nr_e2(buf, mo.conj(), (0, nocc, nocc, nmo), "s1", "s1")
            #: Ht2tril -= numpy.einsum('xkb,ka->xab', tmp.reshape(-1,nocc,nvir), t1)
            tmp = lib.transpose(tmp.reshape(nocc2, nocc, nvir), axes=(0, 2, 1), out=buf)
            tmp = lib.ddot(
                tmp.reshape(nocc2 * nvir, nocc),
                t1,
                1,
                numpy.ndarray((nocc2 * nvir, nvir), buffer=tau),
                0,
            )
            tmp = lib.transpose(tmp.reshape(nocc2, nvir, nvir), axes=(0, 2, 1), out=buf)
            Ht2tril -= tmp.reshape(nocc2, nvir, nvir)
    else:
        assert not with_ovvv
        Ht2tril = eris._contract_vvvv_t2(mycc, tau, mycc.direct, out, log)
    return Ht2tril


class CISD(lib.StreamObject):
    """restricted CISD

    Attributes:
        verbose : int
            Print level.  Default value equals to :class:`Mole.verbose`
        max_memory : float or int
            Allowed memory in MB.  Default value equals to
            :class:`Mole.max_memory`
        conv_tol : float
            converge threshold.  Default is 1e-9.
        max_cycle : int
            max number of iterations.  Default is 50.
        max_space : int
            Davidson diagonalization space size.  Default is 12.
        direct : bool
            AO-direct CISD. Default is False.
        async_io : bool
            Allow for asynchronous function execution. Default is True.
        frozen : int or list
            If integer is given, the inner-most orbitals are frozen from CI
            amplitudes.  Given the orbital indices (0-based) in a list, both
            occupied and virtual orbitals can be frozen in CI calculation.

            >>> mol = gto.M(atom = 'H 0 0 0; F 0 0 1.1', basis = 'ccpvdz')
            >>> mf = scf.RHF(mol).run()
            >>> # freeze 2 core orbitals
            >>> myci = ci.CISD(mf).set(frozen = 2).run()
            >>> # freeze 2 core orbitals and 3 high lying unoccupied orbitals
            >>> myci.set(frozen = [0,1,16,17,18]).run()

    Saved results

        converged : bool
            CISD converged or not
        e_corr : float
            CISD correlation correction
        e_tot : float
            Total CCSD energy (HF + correlation)
        ci :
            CI wavefunction coefficients
    """

    conv_tol = getattr(__config__, "ci_cisd_CISD_conv_tol", 1e-4)
    max_cycle = getattr(__config__, "ci_cisd_CISD_max_cycle", 50)
    max_space = getattr(__config__, "ci_cisd_CISD_max_space", 12)
    lindep = getattr(__config__, "ci_cisd_CISD_lindep", 1e-14)
    # level shift in preconditioner is helpful to avoid singularity and linear
    # dependence basis in davidson diagonalization solver
    level_shift = getattr(__config__, "ci_cisd_CISD_level_shift", 1e-3)
    direct = getattr(__config__, "ci_cisd_CISD_direct", False)
    async_io = getattr(__config__, "ci_cisd_CISD_async_io", True)

    _keys = {
        "conv_tol",
        "max_cycle",
        "max_space",
        "lindep",
        "level_shift",
        "direct",
        "async_io",
        "mol",
        "max_memory",
        "nroots",
        "frozen",
        "chkfile",
        "converged",
        "mo_coeff",
        "mo_occ",
        "e_hf",
        "e_corr",
        "emp2",
        "ci",
    }

    def __init__(self, mf, frozen=None, mo_coeff=None, mo_occ=None):
        from pyscf.scf import hf

        if isinstance(mf, hf.KohnShamDFT):
            raise RuntimeError(
                "CISD Warning: The first argument mf is a DFT object. "
                "CISD calculation should be initialized with HF object.\n"
                "DFT can be converted to HF object with the mf.to_hf() method\n"
            )

        if mo_coeff is None:
            mo_coeff = mf.mo_coeff
        if mo_occ is None:
            mo_occ = mf.mo_occ

        self.mol = mf.mol
        self._scf = mf
        self.verbose = self.mol.verbose
        self.stdout = self.mol.stdout
        self.max_memory = mf.max_memory

        self.nroots = 1
        self.frozen = frozen
        self.chkfile = mf.chkfile

        ##################################################
        # don't modify the following attributes, they are not input options
        self.converged = False
        self.mo_coeff = mo_coeff
        self.mo_occ = mo_occ
        self.e_hf = None
        self.e_corr = None
        self.emp2 = None
        self.ci = None
        self._nocc = None
        self._nmo = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info("")
        log.info("******** %s ********", self.__class__)
        log.info("CISD nocc = %s, nmo = %s", self.nocc, self.nmo)
        if self.frozen is not None:
            log.info("frozen orbitals %s", str(self.frozen))
        log.info("max_cycle = %d", self.max_cycle)
        log.info("direct = %d", self.direct)
        log.info("conv_tol = %g", self.conv_tol)
        log.info("max_cycle = %d", self.max_cycle)
        log.info("max_space = %d", self.max_space)
        log.info("lindep = %d", self.lindep)
        log.info("nroots = %d", self.nroots)
        log.info(
            "max_memory %d MB (current use %d MB)",
            self.max_memory,
            lib.current_memory()[0],
        )
        return self

    @property
    def e_tot(self):
        return numpy.asarray(self.e_corr) + self.e_hf

    @property
    def nstates(self):
        return self.nroots

    @nstates.setter
    def nstates(self, x):
        self.nroots = x

    @property
    def nocc(self):
        return self.get_nocc()

    @nocc.setter
    def nocc(self, n):
        self._nocc = n

    @property
    def nmo(self):
        return self.get_nmo()

    @nmo.setter
    def nmo(self, n):
        self._nmo = n

    def vector_size(self):
        """The size of the vector which was returned from
        :func:`amplitudes_to_cisdvec`
        """
        nocc = self.nocc
        nvir = self.nmo - nocc
        return 1 + nocc * nvir + (nocc * nvir) ** 2

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._scf.reset(mol)
        return self

    get_nocc = ccsd.get_nocc
    get_nmo = ccsd.get_nmo
    get_frozen_mask = ccsd.get_frozen_mask
    get_e_hf = ccsd.get_e_hf

    def kernel(self, ci0=None, eris=None):
        return self.cisd(ci0, eris)

    def cisd(self, ci0=None, eris=None):
        self.e_hf = self.get_e_hf()
        if eris is None:
            eris = self.ao2mo(self.mo_coeff)
        if self.verbose >= logger.WARN:
            self.check_sanity()
        self.dump_flags()

        self.converged, self.e_corr, self.ci = kernel(
            self,
            eris,
            ci0,
            max_cycle=self.max_cycle,
            tol=self.conv_tol,
            verbose=self.verbose,
        )
        self._finalize()
        return self.e_corr, self.ci

    def _finalize(self):
        citype = self.__class__.__name__
        if numpy.all(self.converged):
            logger.info(self, "%s converged", citype)
        else:
            logger.info(self, "%s not converged", citype)
        if self.nroots > 1:
            for i, e in enumerate(self.e_tot):
                logger.note(self, "%s root %d  E = %.16g", citype, i, e)
        else:
            logger.note(
                self, "E(%s) = %.16g  E_corr = %.16g", citype, self.e_tot, self.e_corr
            )
        return self

    def get_init_guess(self, eris=None, nroots=1, diag=None):
        """
        MP2 energy and MP2 initial guess(es) for CISD coefficients.

        Kwargs:
            eris : ccsd._ChemistsERIs (inheriting) object (poss diff for df)
                Contains the various (pq|rs) integrals needed.
            nroots : integer
                Number of CISD solutions to be found.
            diag : numpy array (1D)
                e.g. CISD Hamiltonian diagonal in Slater determinant
                space with HF energy subtracted.

        Returns:
            Tuple of float and numpy array or
            tuple of float and list of numpy arrays (if nroots > 1)
            MP2 energy and initial guess(es) for CISD coefficients.

        """
        if eris is None:
            eris = self.ao2mo(self.mo_coeff)
        nocc = self.nocc
        mo_e = eris.mo_energy
        e_ia = lib.direct_sum("i-a->ia", mo_e[:nocc], mo_e[nocc:])
        ci0 = 1
        ci1 = eris.fock[:nocc, nocc:] / e_ia
        eris_ovvo = _cp(eris.ovvo)
        ci2 = 2 * eris_ovvo.transpose(0, 3, 1, 2)
        ci2 -= eris_ovvo.transpose(0, 3, 2, 1)
        ci2 /= lib.direct_sum("ia,jb->ijab", e_ia, e_ia)
        self.emp2 = numpy.einsum("ijab,iabj", ci2, eris_ovvo)
        logger.info(self, "Init t2, MP2 energy = %.15g", self.emp2)

        if abs(self.emp2) < 1e-3 and abs(ci1).sum() < 1e-3:
            # To avoid ci1 being stuck at local minimum
            ci1 = 1e-1 / e_ia

        ci_guess = amplitudes_to_cisdvec(ci0, ci1, ci2)

        if nroots > 1:
            civec_size = ci_guess.size
            dtype = ci_guess.dtype
            nroots = min(ci1.size + 1, nroots)  # Consider Koopmans' theorem only

            if diag is None:
                idx = range(1, nroots)
            else:
                idx = diag[: ci1.size + 1].argsort()[1:nroots]  # exclude HF determinant

            ci_guess = [ci_guess]
            for i in idx:
                g = numpy.zeros(civec_size, dtype)
                g[i] = 1.0
                ci_guess.append(g)
        return self.emp2, ci_guess

    contract = contract
    make_diagonal = make_diagonal

    def _dot(self, x1, x2, nmo=None, nocc=None):
        if nmo is None:
            nmo = self.nmo
        if nocc is None:
            nocc = self.nocc
        return dot(x1, x2, nmo, nocc)

    def ao2mo(self, mo_coeff=None):
        nmo = self.nmo
        nao = self.mo_coeff.shape[0]
        nmo_pair = nmo * (nmo + 1) // 2
        nao_pair = nao * (nao + 1) // 2
        mem_incore = (max(nao_pair**2, nmo**4) + nmo_pair**2) * 8 / 1e6
        mem_now = lib.current_memory()[0]
        if (
            self._scf._eri is not None
            and (mem_incore + mem_now < self.max_memory)
            or self.mol.incore_anyway
        ):
            return ccsd._make_eris_incore(self, mo_coeff)

        if getattr(self._scf, "with_df", None):
            logger.warn(
                self,
                "CISD detected DF being used in the HF object. "
                "MO integrals are computed based on the DF 3-index tensors.\n"
                "It's recommended to use dfccsd.CCSD for the "
                "DF-CISD calculations",
            )
            return ccsd._make_df_eris_outcore(self, mo_coeff)

        return ccsd._make_eris_outcore(self, mo_coeff)

    def _add_vvvv(self, c2, eris, out=None, t2sym=None):
        # return ccsd._add_vvvv(self, None, c2, eris, out, False, t2sym)
        return _add_vvvv(self, None, c2, eris, out, False, t2sym)

    def amplitudes_to_cisdvec(self, c0, c1, c2):
        return amplitudes_to_cisdvec(c0, c1, c2)

    def cisdvec_to_amplitudes(self, civec, nmo=None, nocc=None, copy=True):
        if nmo is None:
            nmo = self.nmo
        if nocc is None:
            nocc = self.nocc
        return cisdvec_to_amplitudes(civec, nmo, nocc, copy=copy)


def _cp(a):
    return numpy.asarray(a, order="C")


def run(coord, basis="sto-3g", debug=None, approximate=None):
    from pyscf import gto, scf

    mol = gto.M(atom=coord, basis=basis)
    mf = scf.RHF(mol).run()
    import time

    st = time.time()
    myci = CISD(mf)
    if debug:
        myci.verbose = logger.DEBUG1
    myci = myci.run()
    et = time.time()
    print("CISD time:", et - st)
    return myci.e_corr
