from distutils.core import setup
from setuptools import find_packages
from os import path
import pkg_resources  # part of setuptools
from ICD10cmToVec import __version__

setup(
    name='ICD10cmToVec',
    version=__version__,
    packages=find_packages(),
    package_data={'ICD10cmToVec': ['resources/*']},
    url='',
    license='GNU General Public License v3.0',
    author='Wei Ding',
    author_email='davismat@musc.edu',
    description='a package to Vectorize ICD10cm Codes ',
    zip_safe=True

)
