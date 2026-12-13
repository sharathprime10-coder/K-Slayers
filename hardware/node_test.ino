// Wiring test for all three board types. This is NOT the healing firmware.
#include <DHTesp.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

#define ROLE 1   // 1 = sensor, 2 = forwarder, 3 = gateway

const int PIN_DHT = 4, PIN_KILL = 14, LED_OK = 25, LED_FAULT = 26;
const int PIN_VIB = 27, PIN_VOLT = 34, PIN_CURR = 35;

DHTesp dht;
LiquidCrystal_I2C lcd(0x27, 16, 2);
bool alive = true, lastButton = HIGH;

void setLeds(bool fault) {
  digitalWrite(LED_OK, !fault);
  digitalWrite(LED_FAULT, fault);
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_OK, OUTPUT);
  pinMode(LED_FAULT, OUTPUT);
#if ROLE == 1
  dht.setup(PIN_DHT, DHTesp::DHT22);   // real DHT11: use DHTesp::DHT11
  pinMode(PIN_VIB, INPUT_PULLDOWN);
#elif ROLE == 2
  pinMode(PIN_KILL, INPUT_PULLUP);
#else
  lcd.init();
  lcd.backlight();
  lcd.print("Gateway ready");
#endif
  setLeds(false);
}

void loop() {
#if ROLE == 1
  static unsigned long last = 0;
  bool shaking = digitalRead(PIN_VIB);
  setLeds(shaking);
  if (millis() - last >= 2000) {
    last = millis();
    TempAndHumidity t = dht.getTempAndHumidity();
    float volts = analogRead(PIN_VOLT) * 3.3 / 4095 * 5;  // module divides by 5
    float currPin = analogRead(PIN_CURR) * 3.3 / 4095;
    Serial.printf("temp=%.1f C  vib=%d  volt=%.2f V  currPin=%.2f V\n",
                  t.temperature, shaking, volts, currPin);
  }
#elif ROLE == 2
  bool button = digitalRead(PIN_KILL);
  if (lastButton == HIGH && button == LOW) {
    alive = !alive;
    setLeds(!alive);
    Serial.println(alive ? "node restored" : "node killed");
  }
  lastButton = button;
#else
  lcd.setCursor(0, 1);
  lcd.print("Uptime ");
  lcd.print(millis() / 1000);
  lcd.print(" s");
  delay(500);
#endif
  delay(30);
}
