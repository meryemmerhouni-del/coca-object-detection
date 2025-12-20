from ultralytics import YOLO
import cv2
import numpy as np

def draw_custom_box(image, box, label, color, confidence=None):
    """
    Dessine une boîte avec un label personnalisé
    """
    x1, y1, x2, y2 = map(int, box[:4])
    
    # Dessiner le rectangle
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    
    # Préparer le texte
    if confidence is not None:
        text = f"{label} {confidence:.1%}"
    else:
        text = label
    
    # Taille du texte
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    
    # Calculer la taille du texte
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Dessiner un rectangle derrière le texte
    text_bg_x1 = x1
    text_bg_y1 = y1 - text_height - 10
    text_bg_x2 = x1 + text_width + 10
    text_bg_y2 = y1
    
    # Si le texte dépasse en haut, le mettre en bas
    if text_bg_y1 < 0:
        text_bg_y1 = y1
        text_bg_y2 = y1 + text_height + 10
        text_y = y1 + text_height + 5
    else:
        text_y = y1 - 5
    
    # Dessiner le fond du texte
    cv2.rectangle(image, (text_bg_x1, text_bg_y1), (text_bg_x2, text_bg_y2), color, -1)
    
    # Ajouter le texte
    cv2.putText(image, text, (x1 + 5, text_y), font, font_scale, (255, 255, 255), thickness)

def resize_for_display(image, max_width=1200, max_height=800):
    """
    Redimensionne l'image pour l'affichage
    """
    if image is None:
        return None
    
    height, width = image.shape[:2]
    
    # Calculer le ratio
    width_ratio = max_width / width
    height_ratio = max_height / height
    ratio = min(width_ratio, height_ratio)
    
    if ratio >= 1:
        return image
    
    new_width = int(width * ratio)
    new_height = int(height * ratio)
    
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

def add_statistics_panel(image, intruder_count, total_count):
    """
    Ajoute un panneau de statistiques en haut de l'image
    """
    # Créer un panneau en haut
    panel_height = 60
    panel = np.zeros((panel_height, image.shape[1], 3), dtype=np.uint8)
    
    # Couleur du panneau (gris foncé)
    panel[:] = (40, 40, 40)
    
    # Texte des statistiques
    stats_text = f"INTRUS: {intruder_count} | TOTAL: {total_count}"
    
    # Position du texte
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.9
    thickness = 2
    
    # Calculer la taille du texte pour le centrer
    (text_width, text_height), _ = cv2.getTextSize(stats_text, font, font_scale, thickness)
    text_x = (image.shape[1] - text_width) // 2
    text_y = panel_height // 2 + text_height // 2
    
    # Ajouter le texte au panneau
    cv2.putText(panel, stats_text, (text_x, text_y), 
                font, font_scale, (0, 255, 0), thickness)
    
    # Ajouter un indicateur visuel pour les intrus (cercle rouge)
    if intruder_count > 0:
        # Cercle d'alerte
        circle_radius = 15
        circle_x = text_x - circle_radius - 20
        circle_y = panel_height // 2
        
        # Dessiner le cercle rouge
        cv2.circle(panel, (circle_x, circle_y), circle_radius, (0, 0, 255), -1)
        
        # Texte du nombre d'intrus dans le cercle
        intruder_text = str(intruder_count)
        (int_text_width, int_text_height), _ = cv2.getTextSize(intruder_text, font, 0.7, 2)
        int_text_x = circle_x - int_text_width // 2
        int_text_y = circle_y + int_text_height // 2
        
        cv2.putText(panel, intruder_text, (int_text_x, int_text_y),
                   font, 0.7, (255, 255, 255), 2)
    
    # Combiner le panneau avec l'image
    result = np.vstack([panel, image])
    
    return result

def main():
    # 1) Charger le modèle
    model = YOLO(r"D:\STAGE COCA\coca-detect-app\backend\best.pt")
    print("✅ Modèle chargé")
    
    # 2) Lire l'image
    image_path = r"D:\STAGE COCA\coca-detect-app\backend\300d88d8eeb9d7903b4e83e444294178.jpg"
    img_bgr = cv2.imread(image_path)
    
    if img_bgr is None:
        print("❌ Erreur: Image non chargée")
        return
    
    print(f"📏 Taille: {img_bgr.shape[1]}x{img_bgr.shape[0]}")
    
    # 3) Prédiction
    results = model.predict(img_bgr, imgsz=640, conf=0.25)
    
    # 4) Créer une copie pour les annotations personnalisées
    annotated_img = img_bgr.copy()
    
    # 5) Compteurs
    intruder_count = 0
    total_count = 0
    
    # 6) Dessiner les annotations personnalisées
    if len(results[0].boxes) > 0:
        for box in results[0].boxes:
            # Récupérer les coordonnées
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            # Récupérer la classe et la confiance
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            total_count += 1
            
            # Déterminer le label et la couleur selon la classe
            if class_id == 0:  # eccbc_product
                label = "eccbc"
                color = (0, 255, 0)  # Vert (BGR)
            elif class_id == 1:  # intruder
                label = "intrus"
                color = (0, 0, 255)  # Rouge (BGR)
                intruder_count += 1
            else:
                # Pour d'autres classes éventuelles
                if hasattr(model, 'names'):
                    label = model.names[class_id]
                else:
                    label = f"classe_{class_id}"
                color = (255, 0, 0)  # Bleu par défaut
            
            # Dessiner la boîte personnalisée
            draw_custom_box(annotated_img, [x1, y1, x2, y2], label, color, confidence)
    
    # 7) Ajouter les statistiques en console
    print(f"\n📊 STATISTIQUES DE DÉTECTION:")
    print(f"   • Produits ECCBC: {total_count - intruder_count}")
    print(f"   • Intrus détectés: {intruder_count}")
    print(f"   • Total objets: {total_count}")
    
    if intruder_count > 0:
        print(f"   ⚠️  ALERTE: {intruder_count} intrus détectés!")
    
    # 8) Ajouter le panneau de statistiques sur l'image
    annotated_with_stats = add_statistics_panel(annotated_img, intruder_count, total_count)
    
    # 9) Redimensionner pour l'affichage
    display_img = resize_for_display(annotated_with_stats, max_width=1200, max_height=850)
    
    # 10) Afficher
    cv2.namedWindow("Detection - ECCBC", cv2.WINDOW_NORMAL)
    cv2.imshow("Detection - ECCBC", display_img)
    
    print("\n🎮 Contrôles:")
    print("   Échap ou 'q' : Quitter")
    print("   's' : Sauvegarder l'image")
    print("   'c' : Afficher seulement la console")
    
    # 11) Boucle principale
    show_console_info = True
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        
        if key == 27 or key == ord('q'):
            break
        elif key == ord('s'):
            save_path = "detection_eccbc.jpg"
            cv2.imwrite(save_path, annotated_with_stats)
            print(f"💾 Image sauvegardée: {save_path}")
        elif key == ord('c'):
            show_console_info = not show_console_info
            if show_console_info:
                print("\n📊 Statistiques:")
                print(f"   Produits ECCBC: {total_count - intruder_count}")
                print(f"   Intrus: {intruder_count}")
                print(f"   Total: {total_count}")
            else:
                print("\n📊 Informations masquées (appuyez sur 'c' pour afficher)")
    
    cv2.destroyAllWindows()
    print("\n✅ Analyse terminée")
    print(f"📋 Résumé final: {total_count - intruder_count} produits, {intruder_count} intrus")

if __name__ == "__main__":
    main()