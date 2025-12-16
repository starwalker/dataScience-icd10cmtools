
'''
ICD10cmToVecSpark test method

'''
if __name__ == "__main__":
    import findspark
    findspark.init()
    import pandas as pd
    from pyspark.sql import SparkSession
    from ICD10cmToVecSpark.setup_logger import logger
    import logging
    from ICD10cmToVecSpark.feature_extraction import Icd10cmVectorizorEstimator
    with SparkSession.builder.master("local").appName("spark_test").getOrCreate() as spark:
        x =  pd.Series(['Z85 Y77', 'Y77', 'T81.44XA', 'this is a test Y77', None, ''])
        df = spark.createDataFrame(pd.DataFrame(x,  columns=['text']))
        df.show()
        v = Icd10cmVectorizorEstimator(inputCol='text', outputCol='results').fit(df)
        logger.debug('testing transform method ...')
        results = v.transform(df)
        results.show()
        logger.debug('testing transform_to_array_of_strings method ...')
        results = v.transform_to_array_of_strings(df)
        results.show()
        logger.info('ICD10cmToVecSpark test completed')
