
'''
ICD10cmToVec test method

'''

from ICD10cmToVec.utils import _test_tnm_staging_to_dict
from ICD10cmToVec.feature_extraction import _Icd10cmVectorizor_test
from ICD10cmToVec.utils import is_icd10cm,  get_icd10cms, _tokenizer,\
_string_to_icd10cm_gen
import pandas as pd
from ICD10cmToVec.setup_logger import logger
import logging

logger.setLevel(logging.DEBUG)
_test_tnm_staging_to_dict()
_Icd10cmVectorizor_test()
text = 'C49.0 D3A.091 C58 casdf1 , cawdf1.123 C34._'
assert pd.Series(['C49.0','D3A.091','C58', 'casdf1', 'cawdf1.123', 'C34._'])\
.apply(is_icd10cm).sum() == 3
assert pd.Series(list(_tokenizer(text))).apply(is_icd10cm).sum() == 3
assert len(list(_string_to_icd10cm_gen(text))) == 3
