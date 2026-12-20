# informaçoes adicionais probest:

códigos em python usando a biblioteca pandas referente ao trabalho final de probest, para recriar o tratamento e cálculos feitos :
python -m pip install -r codigo/requirements.txt
python codigo/etapa1_eda.py ndt_tests_corrigido.csv
python codigo/etapa2_mle.py ndt_tests_corrigido.csv
python codigo/etapa3_bayes.py ndt_tests_corrigido.csv

python codigo/etapa5_lrt.py ndt_tests_corrigido.csv
python codigo/comparacao_servidores.py ndt_tests_corrigido.csv
Os resultados ficam organizados na pasta tabelas: as três primeiras etapas salvam suas saídas nas subpastas etapa1, etapa2 e etapa3, enquanto os dois últimos scripts geram resultados_lrt.csv e comparacao_servidores.csv diretamente na raiz. Em resultados_lrt.csv, H0 corresponde ao ajuste prévio principal e H1, à análise de sensibilidade.

