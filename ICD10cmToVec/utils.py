import logging
import subprocess
import sys
import json
import pandas as pd
from itertools import chain
import os
import re
from ICD10cmToVec.setup_logger import logger
from pkg_resources import resource_filename
import numpy as np


logger.setLevel(logging.DEBUG)


def tnm_staging_to_dict(sentence):
    '''

    TNM Cancer Stanging,
        CODE Adapted FROM https://claritynlp.readthedocs.io/en/latest/user_guide/intro/overview.html
        ClarityNLP from Georgia Tech.
        This section as Mozilla Public License 2.0 with limitations on Liability, Trademark and warranty

    param sentence: input sent with TNM staing data
    returns dict with
            text             text of the complete code
            start            offset of first char in the matching text
            end              offset of final char in the matching text + 1

            t_prefix         see comments for 'str_prefix_symbols' below
            t_code           X, is, 0, 1, 2, 3, 4
            t_certainty      see comments for 'str_certainty' below
            t_suffixes       a, b, c, d
            t_multiplicity   tumor multiplicity value

            n_prefix         see comments for 'str_prefix_symbols' below
            n_code           X, 0, 1, 2, 3
            n_certainty      see comments for 'str_certainty' below
            n_suffixes       a, b, c, d, mi, sn, i+, i-, mol+, mol-
            n_regional_nodes_examined   integer value
            n_regional_nodes_involved   integer value

            m_prefix         see comments for 'str_prefix_symbols' below
            m_code           X, 0, 1
            m_certainty      see comments for 'str_certainty' below
            m_suffixes       a, b, c, d, i+, mol+, cy+, PUL, OSS, HEP, BRA,
                             LYM, OTH, MAR, PLE, PER, ADR, SKI

            l_code           X, 0, 1
            g_code           X, 1, 2, 3, 4
            v_code           X, 0, 1, 2
            pn_code          X, 0, 1
            serum_code       X, 0, 1, 2, 3

            r_codes          X, 0, 1, 2
            r_suffixes       is, cy+
            r_locations      string

            stage_prefix     y, yp
            stage_number     0, 1, 2, 3, 4
            stage_letter     a, b, c, d

    '''
    resource_name = 'resources/TNMStaging.py'
    path = resource_filename('ICD10cmToVec', resource_name)
    p = subprocess.Popen([sys.executable,
                             path,
                             '-s',
                             str(sentence)],
                             stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE,
                              bufsize=0)
    output, errors = p.communicate()
    if errors:
        logger.debug(F'TNM Staging Decode errors {errors}')
    output = output.decode("utf-8").split('\r\n')
    output = [[w.strip() for w in d.strip().split(':')] for d in output]
    results_dict = {}
    for d in output:
        try:
            if len(d[0]) > 1:
                results_dict[d[0]] = d[1]
            else:
                pass
        except IndexError:
            pass
    try:
        results_dict['Error']
        return {}
    except KeyError:
        return results_dict


def _test_tnm_staging_to_dict():
    sentences = pd.Series([ 'The tumor code is pT0pN1M0.',
            'Another tumor code is pT1pN1bM0, taken from a relevant document.',
            'The code pT1pNXM0, R1 indicates residual metastasis.',
            'This code ypT0pN0M0, R0 indicated no residual metastasis.',
            'Here is another code: pT2cN1cM0.',
            'This code indicates staging: pT4bpN1bM0 (stage IIIC).',
            'The tumor code pT4bpN1bM0 (stage IIIC) also has a stage indication.',
            'pT2bpN1M0 (stage IIIC)',
            'pT3pN2M1, stage IV',
            'T0NXM1, stage IV',
            'T4a N1a M1pul L1 SX',
            'pT3pN1M1; S2 R0is (colon); R1cy+ (liver)',
            'pT1bpN0(0/34) pM1 LYM',
            'ypT2C4(3) N1(2/16) pM1 G1-2VX L1 Pn0; R0 (liver), R1(cy+) (lung)',
            'The first code is pT1bpN0(0/34) pM1 LYM and the second code is '   +\
            'pT2bpN1M0 (stage IIIC).',
            'Tumor A has code ypT2C4(3) N1(2/16) pM1 G1-2VX L1 Pn0; R0 (liver)' +\
            ', R1(cy+) (lung) and tumor B has code pT3pN1M1; S2 R0is (colon); ' +\
            'R1cy+ (liver).', None, ''])
    results = sentences.apply(tnm_staging_to_dict)
    logger.debug(F'TNM Staging Results {str(results)}')
    n_keys = np.array([len(x.keys()) for x in  results]).sum()
    logger.debug(F'NKeys from un TNM Staging test data {n_keys}')
    assert n_keys == 190
    logger.info('TNM Staging Test Completed')


def is_icd10cm(x):
    pattern = '^([A-TV-Za-tv-z]{1}[0-9]{1}[A-Za-z0-9]{1}|[A-TV-Za-tv-z]{1}[0-9]{1}[A-Za-z0-9]{1}.[A-Za-z0-9]{1,6})$'
    if re.search(pattern,x):
        return True
    else:
        return False

def _tokenizer(x):
    x = re.sub('[^A-Z0-9. ]', ' ', x)
    x = re.sub('  ', ' ', x).strip()
    for token in x.split(' '):
        yield token

def _string_to_icd10cm_gen(x):
    gen = _tokenizer(x)
    try:
        while True:
            canidate = next(gen)
            if is_icd10cm(canidate):
                yield canidate

    except StopIteration:
        pass

def get_icd10cms(x):
    results = list( _string_to_icd10cm_gen(x))
    if results:
        logger.debug(F'found ICD10cms: {results}')
    else:
        logger.debug(F'no Icd10cms found from input: {x}')
    return list( _string_to_icd10cm_gen(x))
