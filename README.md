## ICD10cmTools
+ TNM Staging utils
Extracts site information from TNM staging

```python
from  ICD10cmToVec.utils import tnm_staging_to_dict
sentences = pd.Series([ 'The tumor code is pT0pN1M0.',
        'Another tumor code is pT1pN1bM0, taken from a relevant document.',
        'The code pT1pNXM0, R1 indicates residual metastasis.'])
results = sentences.apply(tnm_staging_to_dict)
```


A package to make use ICD10cm codes for machine learning
Examples of Usage


```python
from ICD10cmToVec.feature_extraction import Icd10cmVectorizor
v = Icd10cmVectorizor('chapter')

## feature transformation inside for usage with sklearn pipelines
features = v.transform(['C13.1, C16.3', 'C31.12, C41.'])
print("test cancer chapter:", v.look_up('C13.1, C16.3, C31.12, C41.'))

## shows ICD10cm Section level lookup
v = Icd10cmVectorizor('section')
print("test cancer section:", v.look_up('C13.1, C16.3, C31.12, C41.'))

## shows ICD10cm Base Code level lookup
v = Icd10cmVectorizor('code')
print("test cancer code:", v.look_up('C13.1, C16.3, C31.12, C41.'))

## shows ICD10cm Charleson Comorbity Look up
v = Icd10cmVectorizor('charleson')
print("test cancer charleson:", v.look_up('C13.1, C16.3, C31.12, C41.'))
```

#### Pyspark packages
ICD10cm vectorization with spark package

```python
x =  pd.Series(['Z85 Y77', 'Y77', 'T81.44XA', 'this is a test Y77', None, ''])
df = spark.createDataFrame(pd.DataFrame(x,  columns=['text']))
df.show()
v = Icd10cmVectorizorEstimator(inputCol='text', outputCol='results').fit(df)
logger.debug('testing transform method ...')
results = v.transform(df)
```


to build package dist whl
```sh
python setup.py bdist_wheel
```
