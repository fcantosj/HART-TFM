# VMI

Scripts C# de Unity para integrar el agente MUSA en la interfaz museistica inmersiva de HART.

## Archivos principales

- `AgentManager.cs`: gestiona grabacion de voz, transcripcion, comunicacion por archivos con el agente LangGraph y reproduccion de audioguia.
- `MUSABorder.cs`: estados visuales del borde/interfaz de MUSA.
- `MusaFollower.cs`: seguimiento o posicionamiento de MUSA respecto al usuario/camara.
- `MusaLipSync.cs`: sincronizacion labial/visual con audio.
- `AnimationTransitioner.cs`: transiciones de animacion.

## Integracion

`AgentManager.cs` espera que el agente Python este disponible en `StreamingAssets/LangGraph` dentro del proyecto Unity. La comunicacion se realiza mediante archivos (`input.txt`, `done.flag`, `searching.flag`, `audioguide.wav`), por lo que las rutas deben mantenerse alineadas entre Unity y la carpeta del agente.
