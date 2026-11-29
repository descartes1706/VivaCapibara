# VivaCapibara
Software de proyecto de análisis de información de sensores acelerómetros y giroscopios.
Este repsitorio recopila los software que se han producido a lo largo del proyecto, para la mayoria se utilizó ayuda de inteligencia artificial.
Para replicar este dispositivo, se utilizó un Esp32 Dev kit aunque funciona cualquier placa de desarrollo compatible con ese microcontrolados, si se requiere algun otro MCU asegurese de que sean compatibles con las librerias y de no contar con modulo bluethoot integrado, necesitará adaptar el codigo para utilizar un modulo externo que se comunique por UART o I2C con el microcontrolador.
En el microcontrolador se cargó el sckecht nombrado carrito_esp32.ino.
Este microcontrolador al ensender crea una conexión bluethoot llamada carrito_esp32, al conectarse por bluethoot a la computadora, creará un puerto serial virtual por blethoot emulando una conexión clasica por cable. 
El esp32 desde que se conecta a la computaroda comienza a mandar datos, para recopilarlos se programó el scrip de Python llamado carrito.py, para ejecutarlo abra su terminal y abralo con Python y escriba como bandera el puerto COM al que se refirió el esp32. Escribalo asi --COM10
Para el resto  de archivos de Python son otros scrips previos al software final, estosservian para confirmar la calidad del sensor y la conexión. Para utilizarlos, abralos desde la terminal de la misma forma que el progrsma principal.
Los archivos nombrados simulación, son scrips html que cargan la psicion y velocidad en base al tiempo de el carrito. Estos estan basados en el modelo matemático teórico y experimental.


Software for a project focused on analyzing data from accelerometer and gyroscope sensors.  
This repository compiles the software developed throughout the project, most of which was built with the assistance of artificial intelligence.
To replicate this device, an ESP32 DevKit was used, though any development board compatible with this microcontroller will work. If you choose to use a different MCU, make sure it is compatible with the required libraries. Additionally, if the board does not have a built-in Bluetooth module, you will need to adapt the code to use an external module communicating with the microcontroller via UART or I2C.
The sketch uploaded to the microcontroller is named `carrito_esp32.ino`.  
Upon powering on, the microcontroller creates a Bluetooth connection named `carrito_esp32`. Once paired with a computer via Bluetooth, it establishes a virtual serial port over Bluetooth, emulating a traditional wired connection.
As soon as the ESP32 connects to the computer, it begins transmitting data. To collect this data, a Python script named `carrito.py` was developed. To run it, open your terminal, execute the script with Python, and pass the COM port assigned to the ESP32 as a flag, formatted like this: `--COM10`.
The remaining Python files are preliminary scripts developed prior to the final software. They were used to verify sensor accuracy and connection stability. To use them, run them from the terminal in the same way as the main program.
The files named `simulación` are HTML scripts that load the position and velocity of the cart over time, based on both theoretical and experimental mathematical models.
