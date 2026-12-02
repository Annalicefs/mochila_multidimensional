# Mochila Multidimensional


## 1. Instalar dependências

```bash
pip install -r requirements.txt
```

## 2. Resolver problema da mochila

```bash
python mochila_multidimensional.py
```

## 3. Gerar instâncias

```bash
python gerar_instancia.py
```


## 4. Executar  testes

```bash
python testes.py
```

Configuração padrão:
- 10 sementes por combinação;
- 60 segundos de limite por chamada ao solver;
- 6 processos simultâneos;
- 300 instâncias.


### Gerar somente os gráficos

```bash
python testes.py --somente-graficos
```

### Personalizar parâmetros de execução

```bash
python testes.py --sementes 10 --limite 60 --processos 6
```

