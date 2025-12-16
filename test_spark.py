if __name__ == "__main__":
    from pyspark.sql import SparkSession

    '''
        How to Setup pyspark on ubntu
        # download the .tgz
            Download from  https://spark.apache.org/downloads.html

        # unzip
            tar xvf spark-<vertsion>-bin-hadoop<vertsion>.tgz

        # move to opt.spark folder
            sudo mv spark <vertsion> bin-hadoop <version>/ /opt/spark

        # variable setup
        # add the following to ~/.bashrc
            export SPARK_HOME=/opt/spark
            export PATH=$PATH:$SPARK_HOME/bin:$SPARK_HOME/sbin
            export PYSPARK_PYTHON=python3.8

        # test that spark shell runs
        /opt/spark/bin/spark-shell

        # run this program to test pypsark
    '''
    with SparkSession.builder.master("local").appName("spark_test").getOrCreate() as spark:
        print('creating spark df ...')
        df = spark.createDataFrame([[1,2], [3,4]])
        df.show()

    print('completed ')
