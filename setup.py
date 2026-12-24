from setuptools import find_packages, setup

def readme():
    with open('README.rst') as f:
        return f.read()

setup(
    name='upsilon',
    version='1.2.10+halfperiod.1',
    description='Fork of UPSILoN with a half-period check for eclipsing binaries',
    long_description=readme(),
    platforms=['any'],
    packages=find_packages(),
    include_package_data=True,
    url='https://github.com/MargaritaTSV/Classification_of_Variables',
    license='MIT',
    author='Dae-Won Kim (original package); half-period fork by D. Borodin, D. Dudchenko, M. Rebrikova, L. Golovatsky, M. Tsvetkova',
    install_requires=['numpy>=1.9', 'scikit-learn>=0.24.1', 'scipy>=0.15',
        #'pyfftw>=0.9.2',
    ],
    keywords=['astronomy', 'periodic variables', 'light curves',
        'variability features', 'time-series survey', 'machine learning',
        'classification'],
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Natural Language :: English',
        'Operating System :: OS Independent',
        'Programming Language :: Python :: 3.5',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Scientific/Engineering :: Astronomy'
    ]
)
