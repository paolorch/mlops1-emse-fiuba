"""
FIUBA - CEIA | Operaciones de Aprendizaje Automático I
Proyecto: MLOps I - EMSE Argentina 2018
Alumno: André Paolo Rojas Chacón
Docente: Facundo Adrián Lucianna
Versión: 0.4.0

Validación de las respuestas de EMSE 2018 y contrato de la API.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CuestionarioEMSE(BaseModel):
    """Las 69 preguntas deben estar presentes. Use null para una omisión permitida."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    q1: int | None = Field(ge=3, le=7, description="¿Qué edad tienes?")
    q2: int | None = Field(ge=1, le=2, description="¿Cuál es tu sexo?")
    q3: int | None = Field(ge=1, le=5, description="¿En qué grado o año estás?")
    q4: float | None = Field(ge=1.2, le=2.03, description="¿Cuál es tu estatura, sin zapatos? (Nota: dato en metros)")
    q5: float | None = Field(ge=27, le=187, description="¿Cuánto pesas, sin zapatos?  (Nota: dato en kilogramos.)")
    q6: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia te quedaste con hambre porque no había suficiente comida en tu hogar?")
    q10: int | None = Field(ge=1, le=8, description="Durante los últimos 7 días, ¿cuántos días comiste en un restaurante de comida rápida como  McDonald’s, Burger King, Mostaza, una hamburguesería o panchería?")
    q15: int | None = Field(ge=1, le=8, description="Durante los últimos 12 meses, Cuantas veces fuiste atacado físicamente?")
    q16: int | None = Field(ge=1, le=8, description="Durante los últimos 12 meses, ¿cuántas veces participaste en una pelea  física?")
    q17: int | None = Field(ge=1, le=8, description="En los últimos 12 meses, ¿cuántas veces tuviste una lesión seria o grave?")
    q18: int | None = Field(ge=1, le=8, description="En los últimos 12 meses, ¿cuál fue la lesión más seria o grave que tuviste?")
    q19: int | None = Field(ge=1, le=8, description="Durante los últimos 12 meses, cuál fue la causa de la lesión más seria o grave que tuviste?")
    q22: int | None = Field(ge=1, le=5, description="Durante los últimos 12 meses, ¿con qué frecuencia te sentiste solo o sola?")
    q23: int | None = Field(ge=1, le=5, description="Durante los últimos 12 meses ¿con qué frecuencia estuviste tan preocupado por algo que no podías dormir por la noche?")
    q27: int | None = Field(ge=1, le=4, description="¿Cuántos amigos o amigas muy cercanos tenés?")
    q28: int | None = Field(ge=1, le=8, description="¿Qué edad tenías cuando probaste un cigarrillo por primera vez?")
    q29: int | None = Field(ge=1, le=7, description="Durante los últimos 30 días, ¿cuántos días fumaste cigarrillos?")
    q30: int | None = Field(ge=1, le=7, description="Durante los últimos 30 días ¿cuántos días usaste otra forma de tabaco, como pipa, cigarrillos armados, narguile?")
    q31: int | None = Field(ge=1, le=4, description="Durante los últimos 12 meses ¿alguna vez intentaste dejar de fumar cigarrillos?")
    q32: int | None = Field(ge=1, le=5, description="Durante los últimos 7 días, ¿cuántos días fumaron otras personas en tu presencia?")
    q33: int | None = Field(ge=1, le=5, description="De tus padres o cuidadores, ¿cuál consume alguna forma de tabaco?")
    q34: int | None = Field(ge=1, le=8, description="¿Qué edad tenías cuando tomaste tu primer trago de  de alcohol, algo más que unos pocos sorbos?")
    q35: int | None = Field(ge=1, le=7, description="Durante los últimos 30 días ¿cuántos días tomaste al menos una bebida que contenía alcohol?")
    q36: int | None = Field(ge=1, le=7, description="Durante los últimos 30 días, en los días en que tomaste alcohol ¿cuántos tragos tomaste generalmente por día?")
    q37: int | None = Field(ge=1, le=7, description="Durante los últimos 30 días ¿cómo conseguiste el alcohol que tomaste?")
    q38: int | None = Field(ge=1, le=4, description="Durante tu vida ¿cuántas veces tomaste tanto  alcohol que llegaste a emborracharte?")
    q39: int | None = Field(ge=1, le=4, description="Durante tu vida ¿cuántas veces tuviste problemas con tu familia o amigos, faltaste a la escuela o te metiste  en peleas como resultado de tomar alcohol?")
    q40: int | None = Field(ge=1, le=8, description="¿Qué edad tenías cuando usaste drogas por primera vez?")
    q41: int | None = Field(ge=1, le=5, description="Durante tu vida ¿cuántas veces consumiste marihuana (también conocida como porro, faso, churro)?")
    q42: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿cuántas veces consumiste marihuana (también conocida como porro, faso, churro)?")
    q43: int | None = Field(ge=1, le=5, description="Durante tu vida ¿cuántas veces consumiste anfetaminas o metanfetaminas?")
    q44: int | None = Field(ge=1, le=2, description="¿Alguna vez tuviste relaciones sexuales?")
    q45: int | None = Field(ge=1, le=8, description="¿Qué edad tenías cuando tuviste relaciones sexuales por primera vez?")
    q46: int | None = Field(ge=1, le=7, description="Durante tu vida, ¿con cuántas personas tuviste relaciones sexuales?")
    q47: int | None = Field(ge=1, le=3, description="La última vez que tuviste relaciones sexuales, ¿usaste vos o tu pareja un preservativo, profiláctico, forro o condón?")
    q48: int | None = Field(ge=1, le=4, description="La última vez que tuviste relaciones sexuales, ¿usaste vos o tu pareja algún otro método para evitar el embarazo como interrumpir la penetración antes de tiempo, controlar las fechas del período menstrual para tener relaciones en fechas “seguras”, utilizar pastillas anticonceptivas o cualquier otro método de control del embarazo?")
    q49: int | None = Field(ge=1, le=8, description="Durante los últimos 7 días, ¿cuántos días realizaste una actividad física por un total de al menos 60 minutos por día?")
    q50: int | None = Field(ge=1, le=8, description="Durante los últimos 7 días ¿cuántos días fuiste de tu casa a la escuela, o volviste caminando o en bicicleta?")
    q51: int | None = Field(ge=1, le=6, description="En este año escolar ¿cuántos días en la semana fuiste a clase de educación física en la escuela?")
    q52: int | None = Field(ge=1, le=6, description="Durante un día típico o normal ¿cuánto tiempo pasas sentado viendo televisión, jugando juegos en la computadora, conversando con amigos o haciendo otras cosas que exigen permanecer sentado, como dormir una siesta, leer un libro o chatear?")
    q53: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿cuántos días faltaste a clases o a la escuela sin permiso?")
    q54: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia la mayoría de los estudiantes fueron amables con vos y te prestaron ayuda?")
    q55: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia verificaron tus padres o cuidadores que hacías la tarea?")
    q56: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia entendieron tus padres o cuidadores tus problemas y preocupaciones?")
    q57: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia tus padres o cuidadores realmente sabían lo que estabas haciendo en tu tiempo libre?")
    q58: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia tus padres o cuidadores se metieron en tus cosas sin tu permiso?")
    q59: int | None = Field(ge=1, le=7, description="¿Hasta qué nivel de educación llegó tu padre o cuidador?")
    q60: int | None = Field(ge=1, le=7, description="¿Hasta qué nivel de educación llegó tu madre o cuidadora?")
    q61: int | None = Field(ge=1, le=7, description="Durante los últimos 7 días ¿cuántas veces comiste frutas como manzanas, naranjas, bananas, mandarinas?")
    q62: int | None = Field(ge=1, le=7, description="Durante los últimos 7 días ¿cuántas veces comiste verduras y hortalizas zapallo?")
    q63: int | None = Field(ge=1, le=7, description="Durante los últimos 7 días ¿cuántas veces tomaste una lata, una botella o un vaso de gaseosa, como Coca Cola, Fanta, Pepsi, Seven Up, o Pritty?")
    q64: int | None = Field(ge=1, le=7, description="Durante los últimos 7 días ¿cuántas veces comiste comida salada o snaks, como papas fritas, palitos, chizitos, kesitas, saladix?")
    q65: int | None = Field(ge=1, le=7, description="Durante los últimos 7 días ¿cuántas veces comiste comida alta en grasa, como salchichas, milanesas en paquete, patitas de pollo, hamburguesas?")
    q66: int | None = Field(ge=1, le=2, description="Durante los últimos 12 meses, ¿alguna vez te intimidaron en la escuela?")
    q67: int | None = Field(ge=1, le=2, description="Durante los últimos 12 meses, ¿alguna vez te intimidaron cuando no estabas en la escuela?")
    q68: int | None = Field(ge=1, le=2, description="Durante los últimos 12 meses, ¿alguna vez te intimidaron por internet?")
    q69: int | None = Field(ge=1, le=6, description="Durante los últimos 30 días ¿con qué frecuencia usaste el cinturón de seguridad estando en un auto u otro vehículo a motor?")
    q70: int | None = Field(ge=1, le=6, description="Durante los últimos 30 días ¿qué tan seguido viajaste en un auto u otro vehículo en el que el conductor había tomado alcohol?")
    q71: int | None = Field(ge=1, le=6, description="Durante los últimos 30 días ¿qué tan seguido usaste casco manejando una bicicleta?")
    q72: int | None = Field(ge=1, le=6, description="Durante los últimos 30 días ¿qué tan seguido usaste  un casco al viajar en una moto?")
    q73: int | None = Field(ge=1, le=7, description="¿Qué tipo de bebida alcohólica tomas habitualmente?")
    q74: int | None = Field(ge=1, le=5, description="¿Con quién tomas alcohol habitualmente?")
    q75: int | None = Field(ge=1, le=3, description="Durante los últimos 30 días ¿alguien se negó a venderte alcohol debido a tu edad?")
    q76: int | None = Field(ge=1, le=4, description="Si alguno de tus mejores amigos o amigas te ofreciera una bebida alcohólica ¿la tomarías?")
    q77: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia viste anuncios de alcohol?")
    q78: int | None = Field(ge=1, le=5, description="Durante tu vida ¿cuántas veces consumiste éxtasis también conocida como pasti, bicho)?")
    q79: int | None = Field(ge=1, le=4, description="¿Cuántas veces quedaste embarazada o  dejaste a alguien embarazada?")
    q80: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia tus padres o cuidadores te hicieron sentir ridículo o te menospreciaron/subestimaron (por ejemplo, diciendo que sos un tonto o inútil)?")
    q81: int | None = Field(ge=1, le=5, description="Durante los últimos 30 días ¿con qué frecuencia tus padres o cuidadores te demostraron tener expectativas demasiado altas sobre vos (por ejemplo, que seas una mejor persona o que te vaya mejor en la escuela)?")

    @model_validator(mode="after")
    def validar_respuestas(self):
        """Evita que solo la edad active la inferencia."""
        if all(v is None for k, v in self.model_dump().items() if k != "q1"):
            raise ValueError("Se requiere alguna respuesta además de la edad.")
        return self


class Entrada(BaseModel):
    """Contenedor JSON explícito para rechazar campos adicionales externos."""

    model_config = ConfigDict(extra="forbid")
    features: CuestionarioEMSE


class Resultado(BaseModel):
    """Resultado de investigación retrospectiva sobre la respuesta a q24."""

    clase: str
    probabilidad: float = Field(ge=0, le=1)
    umbral_probabilidad: float = Field(ge=0, le=1)
    version_modelo: int
    aviso: str = "Clasifica la respuesta declarada a q24. Sin valor diagnóstico ni predictivo de intentos futuros."


# Registro real de la EMSE 2018 perteneciente al conjunto TEST.
EJEMPLO = {"features": {
    "q1": 5, "q2": 1, "q3": 2, "q4": 1.61, "q5": 50.0, "q6": 1, "q10": 1,
    "q15": 1, "q16": 1, "q17": 1, "q18": 1, "q19": 1, "q22": 1, "q23": 1,
    "q27": 4, "q28": 1, "q29": 1, "q30": 1, "q31": 1, "q32": 5, "q33": 1,
    "q34": 4, "q35": 1, "q36": 1, "q37": 1, "q38": 1, "q39": 1, "q40": 1,
    "q41": 1, "q42": 1, "q43": 1, "q44": 1, "q45": 1, "q46": 1, "q47": 1,
    "q48": 1, "q49": 1, "q50": 1, "q51": 1, "q52": 1, "q53": 1, "q54": 1,
    "q55": 1, "q56": 1, "q57": 1, "q58": 1, "q59": 1, "q60": 1, "q61": 7,
    "q62": 5, "q63": 1, "q64": 4, "q65": 4, "q66": 1, "q67": 2, "q68": 2,
    "q69": 3, "q70": 3, "q71": 3, "q72": 3, "q73": 1, "q74": 1, "q75": 1,
    "q76": 1, "q77": 1, "q78": 1, "q79": 1, "q80": 1, "q81": 5,
}}
