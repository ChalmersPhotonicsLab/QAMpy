import numpy as np


def partition_value(signal, partitions, codebook, fct):
    L = partitions.shape[0]
    index = 0
    while index < L and signal > fct(partitions[index]):
        index += 1
    return fct(codebook[index])


def adapt_step(mu, err_p, err):
    if err.real*err_p.real > 0 and err.imag*err_p.imag > 0:
        return mu
    else:
        return mu/(1+mu*(err.real*err.real + err.imag*err.imag))

def adapt_step_real(mu, err_p, err):
    if err*err_p > 0:
        return mu
    else:
        return mu/(1+mu*(err*err))

def apply_filter(E, wx):
    pols = E.shape[0]
    Ntaps = wx.shape[1]
    Xest = E.dtype.type(0)
    for k in range(pols):
        for i in range(Ntaps):
            Xest += E[k, i]*wx[k,i]
    return Xest

#pythran export apply_filter_to_signal(float64[:,:], int, float64[:,:,:], int64[:] or None)
#pythran export apply_filter_to_signal(float32[:,:], int, float32[:,:,:], int64[:] or None)
#pythran export apply_filter_to_signal(complex128[:,:], int, complex128[:,:,:], int64[:] or None)
#pythran export apply_filter_to_signal(complex64[:,:], int, complex64[:,:,:], int64[:] or None)
def apply_filter_to_signal(E, os, wx, modes=None):
    """
    Apply a filter to a signal 

    Parameters
    ----------
    E : array_like
        Signal to filter 
    os : int
        oversampling factor
    wx : array_like
        filter taps
    modes : array_like, optional
        mode numbers over which to apply the filters


    Returns
    -------
    output : array_like
        filtered and downsampled signal
    """
    assert os > 0, "oversampling factor must be larger than 0"
    nmodes_max = wx.shape[0]
    Ntaps = wx.shape[-1]
    if modes is None:
        modes = np.arange(nmodes_max)
        nmodes = nmodes_max
    else:
        modes = np.atleast_1d(modes)
        assert np.max(modes) < nmodes_max, "largest mode number is larger than shape of signal"
        nmodes = modes.size
    L = E.shape[1]
    N = (L-Ntaps+1)//os
    output  = np.zeros((nmodes, N), dtype=E.dtype)
    # No collapse(2): it triggers internal compiler errors in GCC with OpenMP.
    #omp parallel for
    for i in range(N):
        for j in range(nmodes):
            Xest = apply_filter(E[:, i*os:i*os+Ntaps], wx[modes[j]])
            output[j, i] = Xest
    return output

#pythran export train_equaliser_realvalued(float32[][], int, int, int, float32, float32[][][], int64[], bool, float32[][], str)
#pythran export train_equaliser_realvalued(float64[][], int, int, int, float64, float64[][][], int64[], bool, float64[][], str)
def train_equaliser_realvalued(E, TrSyms, Niter, os, mu, wx, modes, adaptive, symbols,  method):
    if method == "cma":
        errorfct = cma_error_real
    elif method == "dd":
        errorfct = dd_error_real
    elif method == "dd_data":
        errorfct = dd_data_error_real
    elif method == "sgncma":
        errorfct = sgncma_error_real
    else:
        raise ValueError("Unknown method %s"%method)
    nmodes = E.shape[0]
    ntaps = wx.shape[-1]
    assert symbols.shape[0] == nmodes, "symbols must be at least size of modes"
    assert wx.shape[0] == nmodes, "wx needs to have at least as many dimensions as the maximum mode"
    assert E.shape[1] > TrSyms*os+ntaps, "Field must be longer than the number of training symbols"
    assert modes.max() < nmodes, "Maximum mode number must not be higher than number of modes"
    err = np.zeros((nmodes, TrSyms*Niter), dtype=E.dtype)
    #omp parallel for
    for mode in modes:
        for it in range(Niter):
            for i in range(TrSyms):
                X = E[:, i * os:i * os + ntaps]
                Xest = apply_filter(X,  wx[mode])
                err[mode, it*TrSyms+i] = errorfct(Xest, symbols[mode], i)
                wx[mode] += mu * err[mode, it*TrSyms+i] * X
                if adaptive and i > 0:
                    mu = adapt_step_real(mu, err[mode, it*TrSyms+i], err[mode, it*TrSyms+i-1])
    return err, wx, mu

def cma_error_real(Xest, s1, i):
    d = s1[0] - abs(Xest)**2
    return d*Xest

def sgncma_error_real(Xest, s1, i):
    d = np.sign(s1[0] - abs(Xest)**2)
    return d*np.sign(Xest)

def dd_error_real(Xest, symbs, i):
    symbol, dist, i = det_symbol_argmin(Xest, symbs)
    return (symbol - Xest)*abs(symbol)

def dd_data_error_real(Xest, symbs, i):
    symbol = symbs[i]
    dist = symbol - Xest
    return dist*abs(symbol)


#pythran export train_equaliser(complex128[][], int, int, int, float64, complex128[][][], int64[], bool, complex128[][], str)
#pythran export train_equaliser(complex64[][], int, int, int, float32, complex64[][][], int64[], bool, complex64[][], str)
def train_equaliser(E, TrSyms, Niter, os, mu, wx, modes, adaptive, symbols,  method):
    # Dispatch via an integer code instead of storing the error function in a
    # variable or dict: pythran 0.19 drops an alternative from the resulting
    # function variant. With a variable this fails to compile ("consistent
    # assign"); with a dict it compiles but calls the wrong function for
    # "sbd_data".
    codes = {"mcma": 0, "sgncma": 1, "cma": 1, "cma2": 2, "sbd": 3,
             "rde": 4, "mrde": 5, "mddma": 6, "dd": 7, "sbd_data": 8}
    if method not in codes:
        raise ValueError("Unknown method %s"%method)
    code = codes[method]
    nmodes = E.shape[0]
    ntaps = wx.shape[-1]
    assert symbols.shape[0] == nmodes, "symbols must be at least size of modes"
    assert wx.shape[0] == nmodes, "wx needs to have at least as many dimensions as the maximum mode"
    #assert E.shape[1] > TrSyms*os+ntaps, "Field must be longer than the number of training symbols"
    if os == 1:
        TrSyms == E.shape[1] - ntaps
    assert modes.max() < nmodes, "Maximum mode number must not be higher than number of modes"
    err = np.zeros((nmodes, TrSyms*Niter), dtype=E.dtype)
    #omp parallel for
    for mode in modes:
        for it in range(Niter):
            for i in range(TrSyms):
                X = E[:, i * os:i * os + ntaps]
                Xest = apply_filter(X,  wx[mode])
                err[mode, it*TrSyms+i] = _complex_error(code, Xest, symbols[mode], i)
                #wx[mode] += mu * np.conj(err[mode, it*TrSyms+i]) * X
                wx[mode] += mu * err[mode, it*TrSyms+i] * np.conj(X)
                if adaptive and i > 0:
                    mu = adapt_step(mu, err[mode, it*TrSyms+i], err[mode, it*TrSyms+i-1])
    return err, wx, mu

######################################################
# Error functions
######################################################
def _complex_error(code, Xest, symbs, i):
    if code == 0:
        return mcma_error(Xest, symbs, i)
    elif code == 1:
        return sgncma_error(Xest, symbs, i)
    elif code == 2:
        return cma2_error(Xest, symbs, i)
    elif code == 3:
        return sbd_error(Xest, symbs, i)
    elif code == 4:
        return rde_error(Xest, symbs, i)
    elif code == 5:
        return mrde_error(Xest, symbs, i)
    elif code == 6:
        return mddma_error(Xest, symbs, i)
    elif code == 7:
        return ddlms_error(Xest, symbs, i)
    else:
        return sbd_data_error(Xest, symbs, i)

def cma_error(Xest, s1, i):
    d = s1[0].real - abs(Xest)**2
    return d*Xest

def cma2_error(Xest, s1, i):
    d = s1[0]- Xest**2
    return d*Xest

def sgncma_error(Xest, s1, i):
    d = np.sign(s1[0] - abs(Xest)**2)
    return d*(np.sign(Xest.real)+1j*np.sign(Xest.imag))

def mcma_error(Xest, s1, i):
    J = Xest.dtype.type(1j)
    dr = (s1[0].real - Xest.real**2)
    di = (s1[0].imag - Xest.imag**2)
    return dr*Xest.real + di*Xest.imag*J

def rde_error(Xest, symbs, i):
    codebook, partition = np.array_split(symbs, 2)
    sq = abs(Xest)**2
    r = partition_value(sq, partition, codebook, np.real)
    return Xest*(r-sq)


def mrde_error(Xest, symbs, i):
    J = Xest.dtype.type(1j)
    codebook, partition = np.array_split(symbs, 2)
    sqr = Xest.real**2
    sqi = Xest.imag**2
    r = partition_value(sqr, partition, codebook, np.real) + \
        J * partition_value(sqi, partition, codebook, np.imag)
    return (r.real - sqr)*Xest.real + J*(r.imag - sqi)*Xest.imag


def sbd_error(Xest, symbs, i):
    J = Xest.dtype.type(1j)
    symbol, dist = det_symbol(Xest, symbs)
    return (symbol.real - Xest.real)*abs(symbol.real) + (symbol.imag - Xest.imag)*J*abs(symbol.imag)

def sbd_data_error(Xest, symbs, i):
    J = Xest.dtype.type(1j)
    symbol = symbs[i]
    dist = symbol - Xest
    return dist.real*abs(symbol.real) + dist.imag*J*abs(symbol.imag)

def mddma_error(Xest, symbs, i):
    J = Xest.dtype.type(1j)
    symbol, dist = det_symbol(Xest, symbs)
    return (symbol.real**2 - Xest.real**2)*Xest.real + J*(symbol.imag**2 - Xest.imag**2)*Xest.imag

def ddlms_error(Xest, symbs, i):
    symbol, dist = det_symbol(Xest, symbs)
    return symbol - Xest

def det_symbol_argmin(X, symbs): # this version is about 1.5 times slower than the one below
    dist = np.abs(X-symbs)
    idx = np.argmin(dist)
    return symbs[idx], dist[idx], idx

#pythran export det_symbol(complex128, complex128[])
#pythran export det_symbol(complex64, complex64[])
def det_symbol(X, symbs):
    """
    Decision operator function

    Parameters
    ----------
    X : complex
        sample to make a decision on
    symbs: array_like
        symbol alphabet

    Returns
    -------
    s : complex
        symbol from symbs that was decided on
    d : float
        distance of X from s
    """
    d0 = 1000.
    s = symbs.dtype.type(1)
    for j in range(symbs.shape[0]):
        d = abs(X-symbs[j])**2
        if d < d0:
            d0 = d
            s = symbs[j]
    return s, d0

#pythran export det_symbol_parallel(complex128, complex128[])
#pythran export det_symbol_parallel(complex64, complex64[])
def det_symbol_parallel(X, symbs): # this version can be much faster if not in a tight loop
    """
    Decision operator function. This is the parallel version which can be much faster if not run in a
    tight loop.

    Parameters
    ----------
    X : complex
        sample to make a decision on
    symbs: array_like
        symbol alphabet

    Returns
    -------
    s : complex
        symbol from symbs that was decided on
    d : float
         distance of X from s
    """
    d0 = 1000.
    s = symbs.dtype.type(1)
    d0_priv = d0
    s_priv = s
    ##omp parallel for
    for j in range(symbs.shape[0]):
        d = abs(X-symbs[j])**2
        if d < d0_priv:
            d0_priv = d
            s_priv = symbs[j]
    #omp critical
    if d0_priv < d0:
        d0 = d0_priv
        s = s_priv
    return s, d0

#pythran export make_decision(complex128[], complex128[])
#pythran export make_decision(complex64[], complex64[])
def make_decision(E, symbols):
    """
    Apply decision operator to input signal

    Parameters
    ----------
    E : array_like
        input signal to decide on
    symbols : array_like
        symbol alphabet

    Returns
    -------
    det_symbs : array_like
        decided symbols decision
    """
    # TODO we might want to make this work for ND symbols (would require to use a manual collapse)
    L = E.shape[0]
    M = symbols.shape[0]
    det_symbs = np.zeros_like(E)
    dist = np.zeros(E.shape, dtype=E.real.dtype)
    idx = np.zeros(E.shape, dtype=np.int32)
    #omp parallel for
    for i in range(L):
        s, d, ix = det_symbol_argmin(E[i], symbols)
        dist[i] = d
        det_symbs[i] = s
        idx[i] = ix
    return det_symbs, dist, idx
