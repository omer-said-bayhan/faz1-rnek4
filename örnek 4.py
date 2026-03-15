import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split#veriiyi bolup 20 ye 80 isi
from sklearn.linear_model import LinearRegression #sayı tahmini
from sklearn.ensemble import RandomForestClassifier#sınıflandirma yapmak için
from sklearn.metrics import mean_absolute_error, classification_report


np.random.seed(42)
n_ornek =1000
sicaklik =np.random.normal(25,5,n_ornek)
su_miktari = np.random.normal(500,100,n_ornek)
gubre_miktari = np.random.uniform(10,50,n_ornek)


mahsul_miktari = (sicaklik * 0.5) + (su_miktari * 0.1) + (gubre_miktari * 2) + np.random.normal(0, 5, n_ornek)
#Sıcaklık 0.5 etkilesin, Su 0.1 etkilesin, Gübre ise 2 katı etkilesin En sona eklediğimiz normal0, 5. ise Gürültü küçük tesadüfler.
df =pd.DataFrame({
    'Sicaklik':sicaklik,
    'Su_Miktari':su_miktari,
    'Gubre_Miktari':gubre_miktari,
    'Mahsul_Ton':mahsul_miktari
})

df['Verim_Sinifi'] =(df['Mahsul_Ton']>100).astype(int)#ton degerine bakıyoruz 100 den buyukse true 


plt.figure(figsize=(12,5))


plt.subplot(1,2,1)
sns.scatterplot(data=df,x="Sicaklik",y="Mahsul_Ton",hue= "Verim_Sinifi",palette = "viridis")#nokta grafiği çizer
plt.title("Sıcaklık ve Gübreye Göre Verim")


plt.subplot(1,2,2)
sns.heatmap(df.corr(),annot =True,cmap='YlGnBu')#ısı haritası
plt.title("Değişkenlerin ilişkisi")
plt.tight_layout()
plt.show()

X_reg = df [["Sicaklik","Su_Miktari","Gubre_Miktari"]]
y_reg = df["Mahsul_Ton"]
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)


reg_model =LinearRegression()
reg_model.fit(X_train_r, y_train_r)
reg_tahmin = reg_model.predict(X_test_r)
print(f"--- REGRESYON SONUCU ---")
print(f"Ortalama Hata: {mean_absolute_error(y_test_r, reg_tahmin):.2f} Ton\n")


X_cls =df[["Sicaklik",'Su_Miktari','Gubre_Miktari']]

y_cls= df["Verim_Sinifi"]

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)

cls_model = RandomForestClassifier(n_estimators=100)#100 taen karar ağacı
cls_model.fit(X_train_c, y_train_c)#makine hangi sartlarda yüksek verimi oldugunu öğrenir
cls_tahmin =cls_model.predict(X_test_c)

print(f"--- SINIFLANDIRMA RAPORU ---")
print(classification_report(y_test_c, cls_tahmin))#detaylı karnesi. Precision (doğru tahmin oranı) ve Recall (kaçırılmayan örnek oranı) gibi değerleri gösterir

# --- 5. TAHMİN MOTORU (Yeni Veri Girişi) ---
print("--- SİSTEME YENİ VERİ GİRİLİYOR ---")
yeni_tarla = pd.DataFrame([[30, 600, 45]], columns=['Sicaklik', 'Su_Miktari', 'Gubre_Miktari'])

tahmin_ton = reg_model.predict(yeni_tarla)[0]
tahmin_sinif = cls_model.predict(yeni_tarla)[0]

durum = "YÜKSEK VERİM" if tahmin_sinif == 1 else "STANDART VERİM"
print(f"Bu tarladan beklenen mahsul: {tahmin_ton:.2f} Ton")
print(f"Tahmin Edilen Sınıf: {durum}")