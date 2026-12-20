"""The int8 allele codes that HaplotypeMatrix and GenotypeMatrix store."""

import numpy as np


def as_allele_codes(values, name):
    """``values`` as the int8 codes a genotype or haplotype matrix stores.

    The kernels and every loader work on int8 codes: allele indices for a
    HaplotypeMatrix, alternate-allele counts for a GenotypeMatrix, and
    negative values for missing calls. A wider integer array, such as
    tskit's int32 genotype matrix, would hold the same codes in four or
    eight times the memory, so it is cast after a check that every code
    fits. int8 input is returned unchanged. ``name`` names the array in
    the error messages.
    """
    if values.dtype == np.int8:
        return values
    if values.dtype.kind not in "biu":
        raise TypeError(
            f"{name} must be an integer array of allele codes; got {values.dtype}")
    if values.size and (int(values.min()) < -128 or int(values.max()) > 127):
        raise ValueError(f"{name} hold a code outside the int8 range [-128, 127]")
    return values.astype(np.int8)
