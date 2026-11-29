// Carrito con ESP32 + MPU6050 (GY-521) -> Bluetooth Classic (SPP)
// Solo funciona en el ESP32 original (WROOM/WROVER), no en S3/C3.
// Conexiones I2C: SDA=GPIO25, SCL=GPIO26, VCC=3V3, GND, AD0 a GND (dirección 0x68).
// Ejes que espera el programa de Python: x = adelante, y = izquierda, z = arriba.
// Si el módulo queda montado distinto, cambia los signos SX, SY, SZ.
//
// Salida (una línea por muestra, 100 Hz):  t_us,ax,ay,az,gx,gy,gz
//   ax,ay,az en g   |   gx,gy,gz en °/s

#include <Wire.h>
#include "BluetoothSerial.h"

BluetoothSerial SerialBT;

const int SDA_PIN = 25, SCL_PIN = 26;
const uint8_t MPU_ADDR = 0x68;       // 0x69 si AD0 va a 3V3
const float ACC_SCALE = 8192.0;      // cuentas/g en ±4g
const float GYR_SCALE = 65.5;        // cuentas por °/s en ±500°/s
const uint32_t PERIOD_US = 10000;    // 100 Hz

const int SX = 1, SY = 1, SZ = 1;    // signos para alinear ejes con el carrito

uint32_t nextT;

void wr(uint8_t r, uint8_t v) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(r); Wire.write(v); Wire.endTransmission();
}

bool rd(uint8_t r, uint8_t *b, uint8_t n) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(r);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDR, (int)n) != n) return false;
  for (uint8_t i = 0; i < n; i++) b[i] = Wire.read();
  return true;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  SerialBT.begin("Carrito-ESP32");

  uint8_t id = 0;
  if (rd(0x75, &id, 1)) {
    Serial.print("MPU detectado, WHO_AM_I = 0x"); Serial.println(id, HEX);  // 0x68 normal; algunos clones dan otro valor
  } else {
    Serial.println("MPU6050 NO encontrado (revisa cableado, pines SDA/SCL y direccion 0x68/0x69)");
  }

  wr(0x6B, 0x01);  // despertar, reloj del giroscopio
  delay(50);
  wr(0x1A, 0x03);  // filtro pasa-bajas ~44 Hz
  wr(0x19, 0x04);  // muestreo interno 200 Hz
  wr(0x1B, 0x08);  // gyro ±500 °/s
  wr(0x1C, 0x08);  // acelerómetro ±4 g
  nextT = micros();
}

void loop() {
  if ((int32_t)(micros() - nextT) < 0) return;
  nextT += PERIOD_US;
  if ((int32_t)(micros() - nextT) > 100000) nextT = micros();  // re-sincroniza si se atrasó

  uint8_t b[14];                       // 0x3B..0x48: accel(6), temp(2), gyro(6)
  if (!rd(0x3B, b, 14)) return;
  int16_t r[7];
  for (int i = 0; i < 7; i++) r[i] = (int16_t)((b[2 * i] << 8) | b[2 * i + 1]);

  float ax = SX * r[0] / ACC_SCALE, ay = SY * r[1] / ACC_SCALE, az = SZ * r[2] / ACC_SCALE;
  float gx = SX * r[4] / GYR_SCALE, gy = SY * r[5] / GYR_SCALE, gz = SZ * r[6] / GYR_SCALE;

  char line[120];
  snprintf(line, sizeof(line), "%lu,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f\n",
           (unsigned long)micros(), ax, ay, az, gx, gy, gz);
  if (SerialBT.hasClient()) SerialBT.print(line);
  // Para probar sin Bluetooth, en lugar de la línea anterior usa: Serial.print(line);
}
