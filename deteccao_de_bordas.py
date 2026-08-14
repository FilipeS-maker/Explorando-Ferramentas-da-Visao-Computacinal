# carregamento de bibliotecas
import cv2

# Abertura da imagem

CAMINHO_IMAGEM = f"imagem\dinheiro-moedas-brasileiras-1-real-4.jpg"
AREA_MINIMA = 500

# Definição de Funções

def contar_moedas(caminho_imagem):

    #carregar Imagem
    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        print(f"Imagem não localizada no caminho:{caminho_imagem}, verifique o caminho")
        return
    #Pré-processamento
    cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    desfoque = cv2.GaussianBlur(cinza, (9 ,9), 0)


    #detecção de bordas
    bordas = cv2.Canny(desfoque, 50, 300)

    #Fechar falhas
    Kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    print(f"Kernel utilizado{Kernel}")
    bordas_fechadas = cv2.dilate(bordas,Kernel, iterations=3)

    #encontrar contornos
    contornos, _ = cv2.findContours(bordas_fechadas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #Filtrar contorno muito simples
    quantidade = 0

    for c in contornos:
        area = cv2.contourArea(c)

        if area > AREA_MINIMA:
            quantidade += 1
            (x,y), raio = cv2.minEnclosingCircle(c)
            centro = (int(x), int(y))
            raio = int(raio)

            #desenha circulos
            cv2.circle(imagem, centro, raio, (0, 255, 0), 2)
            cv2.putText(imagem, str(quantidade),(centro[0] - 10, centro[1] + 5), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.7, (0, 0, 255), 2)

    print(f"Total de moedas encontradas: {quantidade}")

    #mostar quantidades Lado a Lado
    cv2.imshow("borda detectada (Canny)", bordas_fechadas)
    cv2.imshow(f"Moedas Contadas: {quantidade}", imagem)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    contar_moedas(CAMINHO_IMAGEM)