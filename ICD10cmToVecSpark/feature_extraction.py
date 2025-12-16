import logging
import pandas as pd
from pyspark.sql.types import *
from pyspark.sql.functions import *
from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable, MLReadable, MLWritable
from pyspark.ml import Estimator, Transformer
from pyspark import keyword_only
import numpy as np
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.linalg import SparseVector, VectorUDT
from pyspark.ml.param.shared import Param, Params, TypeConverters
from ICD10cmToVec.feature_extraction import Icd10cmVectorizor
from pyspark.ml.linalg import SparseVector
from pyspark.ml.feature import VectorSlicer
from ICD10cmToVec.utils import *

class HasLevel(Params):
    "Mixin to store level to encode icd10cm codes\
    One of the following {'code', 'chapter', 'section', 'charleson'}"
    def __init__(self):
        super(HasLevel, self).__init__()
        self.level = Param(self, "level", "level to encode icd10cm codes\
        One of the following {'code', 'chapter', 'section', 'charleson'}",
                               typeConverter=TypeConverters.toString)

    def getLevel(self):
        return self.getOrDefault(self.level)

class HasInputCol(Params):
    '''
    MixIn for pyspark estimators and models to track features names
    '''
    def __init__(self):
        super(HasInputCol, self).__init__()
        self.inputCol = Param(self, "inputCol", "string column name in input array col",
                                  typeConverter=TypeConverters.toString)

    def getInputCol(self):
        return self.getOrDefault(self.inputCol)

class HasOutputCol(Params):
    '''
    Mixin for col where transform output is stored
    '''

    def __init__(self):
        super(HasOutputCol, self).__init__()
        self.outputCol = Param(self, "outputCol", "column name output",
                               typeConverter=TypeConverters.toString)

    def getOutputCol(self):
        return self.getOrDefault(self.outputCol)


class Icd10cmVectorizorTransformer(Transformer, HasInputCol, HasOutputCol, HasLevel):
    '''
    Icd10cmVectorizor
    This method is intended to transform strings of ic10cm codes into
    one hot encode arrays of variables, at different levels of grouping
    The method is designed for use as part of sklearn pipelines and operates
    sparsly under the hood
        param level: str
            One of the following {'code', 'chapter', 'section', 'charleson'}
            sets the level to one hot encode icd10cm codes to
        param remainder: str , set to 'drop' or 'passthrough'
            for compatablity with sklearn pipelines
        param sparse: bool return scipy coo_matrix, or if false returns nummpy
        in the transform method
    '''

    @keyword_only
    def __init__(self, inputCol, outputCol, level='code'):
        '''
        param inputCol: str
        param outputCol: str
        param level: str level to one hot encode
                {'code', 'chapter', 'section', 'charleson'}
        '''
        super(Icd10cmVectorizorTransformer, self).__init__()
        self.setParams(inputCol=inputCol, outputCol=outputCol, level=level)

    @keyword_only
    def setParams(self, **kwargs):
        '''
        internal method that sets parameters
        '''
        self._set(**kwargs)

    def _get_sparse_vector(self, text):
        '''
        _get_sparse_vector

        One Hot Encoding of icd10cm Codes
        internal method that takes raw text and returns a SparseVector
        param text: str
        return pyspark.ml.linalg.SparseVector
        '''

        level = self.getLevel()
        vectorizor = Icd10cmVectorizor(level=level,
        remainder='drop',
        sparse=True)
        text = str(text)
        codes = get_icd10cms(text)
        indicies = vectorizor._look_up(codes)
        n_features = len(vectorizor.get_feature_names())
        if indicies:
            n_indicies = len(indicies )
            d = dict(zip([i+1 for i in indicies], [1]*n_indicies))
            return SparseVector(n_features, d)
        else:
            return SparseVector(n_features, {})


    def _get_array_of_strings(self, x):
        '''
        _get_array_of_strings

        internal method that takes raw text and list of categories
        param text: str
        return list of str categories
        '''
        level = self.getLevel()
        vectorizor = Icd10cmVectorizor(level=level,
        remainder='drop',
        sparse=True)
        results = vectorizor.get_code_groups_from_string(x)
        return results

    def get_feature_names(self):
        '''
        returns: list of feature names for the resuting output array of the
        transform method
        '''
        level = self.getLevel()
        vectorizor = Icd10cmVectorizor(level=level,remainder='drop',
        sparse=False)
        return vectorizor.get_feature_names()

    def _transform(self, df):
        '''
        primary transform method (called by Transform class)
        param df: pyspark data frame with inputCol StringType() column
        return: pyspark data frame with outputCol VectorUDT() column
            of sparse features
        '''
        inputCol = self.getInputCol()
        outputCol = self.getOutputCol()
        _get_vectors_udf = udf(self._get_sparse_vector, VectorUDT())
        df = df.withColumn(outputCol,_get_vectors_udf(inputCol))
        return df

    def transform_to_array_of_strings(self, df):
        '''
        primary transform method (called by Transform class)
        param df: pyspark data frame with inputCol StringType() column
        return: pyspark data frame with outputCol ArrayType(StringType())

        '''

        inputCol = self.getInputCol()
        outputCol = self.getOutputCol()
        _get_vectors_udf = udf(self._get_array_of_strings, ArrayType(StringType()))
        df = df.withColumn(outputCol,_get_vectors_udf(inputCol))
        return df


class Icd10cmVectorizorEstimator(Estimator, HasInputCol, HasOutputCol, HasLevel):
    @keyword_only
    def __init__(self, inputCol, outputCol, level='code'):

        '''
        param inputCol: str
        param outputCol: str
        param level: str level to one hot encode
                {'code', 'chapter', 'section', 'charleson'}
        '''
        super(Icd10cmVectorizorEstimator, self).__init__()
        self.setParams(inputCol=inputCol, outputCol=outputCol, level=level)

    @keyword_only
    def setParams(self, **kwargs):
        '''
        internal parameter setting method
        '''
        self._set(**kwargs)

    def _fit(self, df):
        '''
        internal method called the Estimator class
        to maintain capability with mllib pipelines
        param df: pyspark data DataFrame
        returns Icd10cmVectorizorTransformer
        '''
        return Icd10cmVectorizorTransformer(inputCol=self.getInputCol(),
        outputCol=self.getOutputCol(), level=self.getLevel())
