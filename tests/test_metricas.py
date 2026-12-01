from app.avaliacao.metricas import Caixa, avaliar, criterios

CLASSES_TESTE = ["short", "spur"]


def test_metricas_perfeitas_e_com_erros():
    gabarito = [Caixa("short", 0, 0, 10, 10), Caixa("spur", 50, 50, 60, 60)]
    resultado_perfeito = avaliar(
        [(gabarito, [Caixa(caixa.classe, caixa.x1, caixa.y1, caixa.x2, caixa.y2, 0.9) for caixa in gabarito])],
        CLASSES_TESTE,
        0.25,
    )
    assert (
        resultado_perfeito["geral"]["recall"] == 1
        and resultado_perfeito["geral"]["precisao"] == 1
        and resultado_perfeito["geral"]["map50"] == 1
    )
    predicoes = [Caixa("short", 0, 0, 10, 10, 0.9), Caixa("short", 100, 100, 110, 110, 0.8)]  # 1 VP, 1 FP, 1 FN
    resultado_parcial = avaliar([(gabarito, predicoes)], CLASSES_TESTE, 0.25)
    assert resultado_parcial["geral"]["recall"] == 0.5 and resultado_parcial["geral"]["precisao"] == 0.5
    assert criterios(resultado_parcial, 2.0) == {
        "C1_recall_>=_90%": False,
        "C2_precisao_>=_70%": False,
        "C3_latencia_<_5s": True,
    }
    # abaixo da confiança de operação não conta para recall/precisão
    resultado_baixa_conf = avaliar([(gabarito, [Caixa("short", 0, 0, 10, 10, 0.1)])], CLASSES_TESTE, 0.25)
    assert resultado_baixa_conf["geral"]["recall"] == 0 and resultado_baixa_conf["por_classe"]["short"]["ap50"] == 1
