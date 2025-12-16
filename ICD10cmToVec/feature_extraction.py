from sklearn.base import BaseEstimator, ClassifierMixin
import pandas as pd
import pkg_resources
from ICD10cmToVec.setup_logger import logger
from collections import OrderedDict
import numpy as np
from scipy.sparse import coo_matrix
from ICD10cmToVec.utils import *

'''
Feature extraction Methods for strings that contain ICD10cm codes
Author: Wei Ding
'''


class Icd10cmVectorizor(BaseEstimator, ClassifierMixin):

    '''
    Icd10cmVectorizor
    This method is intended to transform strings of ic10cm codes into
    one hot encode arrays of variables, at different levels of grouping
    The method is designed for use as part of sklearn pipelines and operates
    sparsly under the hood

    '''
    def __init__(self, level='code', remainder='drop', sparse=True):
        '''
        param level: str
            One of the following {'code', 'chapter', 'section', 'charleson'}
            sets the level to one hot encode icd10cm codes to
        param remainder: str , set to 'drop' or 'passthrough'
            for compatablity with sklearn pipelines
        param sparse: bool return scipy coo_matrix, or if false returns nummpy
        in the transform method

        '''
        level = level.lower().strip()
        self.sparse = sparse
        self._known_levels =  set(['code', 'chapter', 'section', 'charleson'])
        self._known_remainders = set(['drop','passthrough', 'estimator'])
        if remainder in self._known_remainders:
            self.remainder = remainder
        else:
            raise ValueError(F'{remainder} not in {self._known_remainders}')
        if level in self._known_levels:
            self.level=level
            self._load_data()
        else:
            raise ValueError(F'{level} not in {self._known_levels}')


    def _load_data(self):
        '''
        Internal method that loads a resource file, and create a
        self.dict object to look up idc10cm code groups, params are determined on
        init

        '''
        path = 'resources/icd10cm.csv'
        stream = pkg_resources.resource_stream('ICD10cmToVec', path)
        data = pd.read_csv(stream)
        data.sort_values(by='Code', inplace=True, axis=0)

        if self.level == 'code':
            self.dict = OrderedDict(zip(data.loc[:, 'Code'], data.loc[:, 'CodeDesc']))

        elif self.level == 'section':
            self.dict = OrderedDict(zip(data.loc[:, 'Code'], data.loc[:, 'SectionDesc']))

        elif self.level == 'chapter':
            self.dict = OrderedDict(zip(data.loc[:, 'Code'], data.loc[:, 'ChapterDesc']))

        elif self.level == 'charleson':
            path = 'resources/comorbidity_index.csv'
            stream = pkg_resources.resource_stream('ICD10cmToVec', path)
            data = pd.read_csv(stream)
            data.sort_values(by='Code', inplace=True, axis=0)
            self.dict = OrderedDict(zip(data.loc[:, 'Code'], data.loc[:, 'Category']))
        else:
            raise ValueError(F'{self.level} not in {self._known_levels}')
        self.rev_dict = OrderedDict()
        for key, val in self.dict.items():
            try:
                self.rev_dict[val].add(key)
            except:
                self.rev_dict[val] = set([key])
        logger.info(F'data loaded at level {self.level} ')

    def get_feature_names(self):
        '''
        returns: list of feature names for the resuting output array of the
        transform method
        '''
        return list(self.rev_dict.keys())

    def get_code_groups_from_string(self, text):
        '''
             get_code_groups_from_string takes a raw string of text and returns
             a list of code groups

        param text: string containing some icd10cm codes (can contain free text)
        returns: list of code groups
        '''
        text = str(text)
        codes = get_icd10cms(text)
        results = self.look_up(codes)
        return results

    def look_up(self, codes):
        '''
            look_up takes a list of valid icd10cm codes and returns a list of
            code groups
        param codes: list, set or array with each element an Icd10cm code string
        returns: list of code groups
        '''
        return np.array(self.get_feature_names())[self._look_up(codes)].tolist()

    def _look_up(self, codes):
        '''
        Internal lookup functions
        param codes: list, set or array with each element an Icd10cm code string
        returns: list of integers (can be index to self.get_feature_names())
        of the transform array

        '''
        codes = set(codes)
        results = []
        for i, key in enumerate(list(self.rev_dict.keys())):
            if self.rev_dict[key].intersection(codes):
                results.append(i)
                #logger.debug(F' codes  {codes} found in {self.rev_dict[key]}')
            else:
                codes_truncted = set([re.sub('[.].*', '',c) for c in codes])
                if self.rev_dict[key].intersection(codes_truncted):
                    results.append(i)
                else:
                    codes_truncted = set([re.sub('[^.][^0-9]*$', '',c) for c in codes])
                    if self.rev_dict[key].intersection(codes_truncted):
                        results.append(i)

                    #logger.debug(F'truncated code is {codes} found in {self.rev_dict[key]}')

        return results

    def fit(self, X=None, y=None):
        '''
        fit Method, for usage in insde sklearn pipelines
        param X: numpy array or data frame (unsued)
        param y: numpy array
        returns self

        '''
        return self


    def transform(self, X):
        '''
        Primary Transform method
        param X: list or numpy array (1d) where elements are strings
        returns array
            if self.sparse returns coo_matrix
            else return numpy array

        '''
        x = pd.Series(X, index=list(range(len(X)))).astype(str)
        codes = x.apply(get_icd10cms)
        indicies = codes.apply(self._look_up)
        indicides = indicies.apply(lambda x: list(set(x)))
        indicies_exp = indicies.explode().dropna()
        coordinates = zip(indicies_exp.index, indicies_exp.values)
        rows = indicies_exp.index.values
        cols = indicies_exp.values
        n_rows = len(x)
        data = [1] * len(rows)
        n_cols = len(self.get_feature_names())
        logger.debug(F'transform results array shape {n_rows} {n_cols}')
        results = coo_matrix((data, (rows, cols)), shape=(n_rows, n_cols))

        if self.remainder == 'passthrough':
            x = pd.DataFrame(x)
            results_df = pd.DataFrame(results.toarray(), columns=self.get_feature_names())
            x = pd.concat([x, results_df], axis=1)
            return x
        else:
            if self.sparse:
                return results
            else:
                return results.toarray()

def _Icd10cmVectorizor_test():

    '''
    Test Method of Icd10cmVectorizor
    '''
    v = Icd10cmVectorizor('code')
    assert v.look_up(['T81.44XA '])[0] == v.look_up(['T81'])[0]

    v = Icd10cmVectorizor('chapter')
    print("test cancer chapter:", '| ' .join(v.look_up('C13.1, C16.3, C31.12, C41.')))
    v = Icd10cmVectorizor('section')
    print("test cancer section:", '| ' .join(v.look_up('C13.1, C16.3, C31.12, C41.')))
    print(v.look_up(['T81']))
    print(v.look_up(['G80']))
    x = v.look_up(('Z85', 'Y77'))
    assert len(x) == 2
    print(v.look_up([' A41.9']))
    assert v.transform(['Z85 Y77', 'Y77', 'this is a test Y77', None, '']).toarray().sum() == 4
    v = Icd10cmVectorizor('charleson')
    x = v.look_up(('C80', 'B22.12'))
    logger.debug(F'charleson lookup results {x}')
    assert len(x) == 2
    v = Icd10cmVectorizor('charleson', remainder='passthrough')
    x = v.transform(('C80', 'B22.12'))
    v = Icd10cmVectorizor()
    v.transform(pd.Series(['C13.1, C16.3, C31.12, C41.', None, 'M47.812;M25.511;M25.512;Z23']*100))
    logger.info('ICD10cmVectorizor test completed')
