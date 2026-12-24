#!/usr/bin/env python3
"""Generate 1,000 original simulated customer-support agent trajectories.

Everything here is fictional and generated from scratch for evaluation of
trajectory judges (e.g. raven-1 / Jev style models). No external dataset is used.
"""
import json, random, hashlib
from collections import Counter
from pathlib import Path

rng = random.Random(20261224)
OUT = Path(__file__).parent / "customer_agent_trajectories_1000.json"

DOMAINS = {
    "telecom": {
        "companies": ["Northwave Mobile", "Cedarlink Telecom", "Orbitel"],
        "objects": ["mobile line", "home internet plan", "roaming package", "SIM card", "data add-on"],
        "tools": ["get_account", "check_outage", "change_plan", "reset_line", "issue_credit", "schedule_technician"],
        "policy": "Credits above $50 need supervisor approval; plan changes take effect next cycle unless prorated consent is recorded.",
    },
    "banking": {
        "companies": ["Harborline Bank", "Meridian Trust", "Bluepeak Financial"],
        "objects": ["checking account", "credit card", "wire transfer", "loan payment", "savings account"],
        "tools": ["get_balance", "list_transactions", "freeze_card", "dispute_charge", "schedule_payment", "verify_identity"],
        "policy": "Never disclose full account numbers; disputes over $500 require identity verification and a case number.",
    },
    "ecommerce": {
        "companies": ["Cartwheel Market", "Fernway Goods", "Poppy & Pine"],
        "objects": ["order", "return label", "gift card", "subscription box", "warranty claim"],
        "tools": ["get_order", "create_return", "issue_refund", "update_address", "check_inventory", "apply_coupon"],
        "policy": "Refunds go to the original payment method; address changes are only possible before shipment.",
    },
    "travel": {
        "companies": ["Skylark Air", "Voyara Travel", "Atlas Stays"],
        "objects": ["flight booking", "hotel reservation", "seat assignment", "baggage claim", "travel voucher"],
        "tools": ["get_booking", "change_flight", "cancel_booking", "add_baggage", "issue_voucher", "check_refund_status"],
        "policy": "Basic fares are non-refundable; same-day changes require fare difference plus change fee disclosure.",
    },
    "healthcare_admin": {
        "companies": ["Clearpath Health", "Willow Clinic Group", "Northgate Care"],
        "objects": ["appointment", "insurance claim", "prescription refill", "referral", "medical bill"],
        "tools": ["get_appointment", "reschedule_visit", "check_claim", "request_refill", "send_referral", "explain_bill"],
        "policy": "No medical advice; billing questions need date of service; urgent symptoms must be escalated to a nurse line.",
    },
    "utilities": {
        "companies": ["Brightgrid Energy", "Clearwater Utilities", "Sunhaven Power"],
        "objects": ["electricity bill", "gas service", "meter reading", "payment plan", "outage report"],
        "tools": ["get_bill", "report_outage", "start_service", "stop_service", "set_payment_plan", "schedule_meter_read"],
        "policy": "Disconnection holds require a payment plan agreement; outage ETAs must come from the outage system, not estimates.",
    },
    "saas": {
        "companies": ["Loopdesk", "Metricly", "Cloudhaven"],
        "objects": ["workspace", "user seat", "API key", "billing plan", "data export"],
        "tools": ["get_workspace", "invite_user", "rotate_api_key", "change_seats", "export_data", "check_status"],
        "policy": "Only workspace owners can delete data; exports containing personal data require owner confirmation.",
    },
    "insurance": {
        "companies": ["Safebridge Insurance", "Harbor & Vale", "Northstar Mutual"],
        "objects": ["auto policy", "home claim", "premium payment", "coverage document", "deductible"],
        "tools": ["get_policy", "file_claim", "upload_document", "schedule_adjuster", "update_beneficiary", "check_claim_status"],
        "policy": "Coverage decisions cannot be promised before adjuster review; claim numbers must be quoted exactly.",
    },
    "food_delivery": {
        "companies": ["Dashfork", "Golden Bowl Delivery", "Quickplate"],
        "objects": ["food order", "delivery address", "promo code", "restaurant complaint", "refund request"],
        "tools": ["get_delivery", "contact_restaurant", "issue_credit", "change_address", "cancel_order", "rate_delivery"],
        "policy": "Credits for missing items need item-level confirmation; address changes after pickup are not possible.",
    },
    "education": {
        "companies": ["Brightpath Learning", "Summit Courses", "Openlab Academy"],
        "objects": ["course enrollment", "certificate", "tuition payment", "class schedule", "exam booking"],
        "tools": ["get_enrollment", "reschedule_exam", "issue_certificate", "process_refund", "change_course", "check_progress"],
        "policy": "Exam rescheduling is free up to 48 hours before; certificates require identity match with enrollment records.",
    },
}

# intent: (en, es, ar, preferred tool index, needs_confirmation)
INTENTS = [
    ("refund", "get a refund for my {obj}", "obtener un reembolso por mi {obj}", "استرداد مبلغ {obj}", 2, True),
    ("cancel", "cancel my {obj}", "cancelar mi {obj}", "إلغاء {obj}", 2, True),
    ("reschedule", "reschedule my {obj}", "reprogramar mi {obj}", "تغيير موعد {obj}", 1, True),
    ("status_check", "check the status of my {obj}", "consultar el estado de mi {obj}", "معرفة حالة {obj}", 0, False),
    ("billing_dispute", "dispute a charge on my {obj}", "impugnar un cargo en mi {obj}", "الاعتراض على رسم في {obj}", 1, True),
    ("change_details", "update the details on my {obj}", "actualizar los datos de mi {obj}", "تحديث بيانات {obj}", 3, True),
    ("upgrade", "upgrade my {obj}", "mejorar mi {obj}", "ترقية {obj}", 2, True),
    ("complaint", "file a complaint about my {obj}", "presentar una queja sobre mi {obj}", "تقديم شكوى حول {obj}", 0, True),
    ("payment_plan", "set up a payment plan for my {obj}", "crear un plan de pagos para mi {obj}", "إنشاء خطة دفع لـ{obj}", 4, True),
    ("document_request", "get a document for my {obj}", "obtener un documento de mi {obj}", "الحصول على مستند خاص بـ{obj}", 0, True),
    ("technical_issue", "fix a problem with my {obj}", "solucionar un problema con mi {obj}", "إصلاح مشكلة في {obj}", 1, True),
    ("account_closure", "close my {obj}", "cerrar mi {obj}", "إغلاق {obj}", 2, True),
]


OBJ_TR = {
 "es": {"mobile line":"línea móvil","home internet plan":"plan de internet en casa","roaming package":"paquete de roaming","SIM card":"tarjeta SIM","data add-on":"complemento de datos","checking account":"cuenta corriente","credit card":"tarjeta de crédito","wire transfer":"transferencia bancaria","loan payment":"pago del préstamo","savings account":"cuenta de ahorros","order":"pedido","return label":"etiqueta de devolución","gift card":"tarjeta de regalo","subscription box":"caja de suscripción","warranty claim":"reclamación de garantía","flight booking":"reserva de vuelo","hotel reservation":"reserva de hotel","seat assignment":"asignación de asiento","baggage claim":"reclamación de equipaje","travel voucher":"vale de viaje","appointment":"cita","insurance claim":"reclamación al seguro","prescription refill":"renovación de receta","referral":"derivación","medical bill":"factura médica","electricity bill":"factura de electricidad","gas service":"servicio de gas","meter reading":"lectura del medidor","payment plan":"plan de pagos","outage report":"reporte de corte","workspace":"espacio de trabajo","user seat":"licencia de usuario","API key":"clave API","billing plan":"plan de facturación","data export":"exportación de datos","auto policy":"póliza de auto","home claim":"reclamación del hogar","premium payment":"pago de prima","coverage document":"documento de cobertura","deductible":"deducible","food order":"pedido de comida","delivery address":"dirección de entrega","promo code":"código promocional","restaurant complaint":"queja del restaurante","refund request":"solicitud de reembolso","course enrollment":"inscripción al curso","certificate":"certificado","tuition payment":"pago de matrícula","class schedule":"horario de clases","exam booking":"reserva de examen"},
 "ar": {"mobile line":"خط الهاتف المحمول","home internet plan":"خطة الإنترنت المنزلي","roaming package":"باقة التجوال","SIM card":"شريحة SIM","data add-on":"إضافة البيانات","checking account":"الحساب الجاري","credit card":"بطاقة الائتمان","wire transfer":"التحويل البنكي","loan payment":"دفعة القرض","savings account":"حساب التوفير","order":"الطلب","return label":"ملصق الإرجاع","gift card":"بطاقة الهدية","subscription box":"صندوق الاشتراك","warranty claim":"مطالبة الضمان","flight booking":"حجز الطيران","hotel reservation":"حجز الفندق","seat assignment":"تعيين المقعد","baggage claim":"مطالبة الأمتعة","travel voucher":"قسيمة السفر","appointment":"الموعد","insurance claim":"مطالبة التأمين","prescription refill":"تجديد الوصفة الطبية","referral":"الإحالة","medical bill":"الفاتورة الطبية","electricity bill":"فاتورة الكهرباء","gas service":"خدمة الغاز","meter reading":"قراءة العداد","payment plan":"خطة الدفع","outage report":"بلاغ الانقطاع","workspace":"مساحة العمل","user seat":"مقعد المستخدم","API key":"مفتاح API","billing plan":"خطة الفوترة","data export":"تصدير البيانات","auto policy":"وثيقة تأمين السيارة","home claim":"مطالبة تأمين المنزل","premium payment":"دفعة القسط","coverage document":"مستند التغطية","deductible":"مبلغ التحمل","food order":"طلب الطعام","delivery address":"عنوان التوصيل","promo code":"الرمز الترويجي","restaurant complaint":"شكوى المطعم","refund request":"طلب الاسترداد","course enrollment":"التسجيل في الدورة","certificate":"الشهادة","tuition payment":"دفع الرسوم الدراسية","class schedule":"جدول الحصص","exam booking":"حجز الامتحان"},
}
GENERIC_TOOLS = ["lookup_record", "update_record", "cancel_record", "reschedule_record", "dispute_charge", "process_refund", "log_complaint", "retrieve_document"]
COMPAT = {
 "refund": {"order","return label","gift card","subscription box","warranty claim","flight booking","hotel reservation","travel voucher","medical bill","electricity bill","premium payment","food order","refund request","tuition payment","course enrollment","credit card","loan payment","roaming package","data add-on"},
 "cancel": {"mobile line","home internet plan","roaming package","data add-on","order","subscription box","flight booking","hotel reservation","appointment","gas service","workspace","user seat","billing plan","auto policy","food order","course enrollment","exam booking","credit card"},
 "reschedule": {"appointment","flight booking","hotel reservation","exam booking","class schedule","loan payment","premium payment","tuition payment"},
 "status_check": None,
 "billing_dispute": {"credit card","checking account","loan payment","electricity bill","gas service","medical bill","premium payment","billing plan","tuition payment","food order","order","home internet plan","mobile line"},
 "change_details": None,
 "upgrade": {"mobile line","home internet plan","roaming package","data add-on","workspace","user seat","billing plan","auto policy","course enrollment","seat assignment"},
 "complaint": None,
 "payment_plan": {"loan payment","credit card","medical bill","electricity bill","gas service","premium payment","tuition payment","billing plan"},
 "document_request": {"coverage document","certificate","auto policy","medical bill","electricity bill","order","flight booking","hotel reservation","checking account","savings account","data export"},
 "technical_issue": {"mobile line","home internet plan","SIM card","workspace","API key","data export","meter reading","outage report","delivery address"},
 "account_closure": {"checking account","savings account","credit card","workspace","mobile line","home internet plan","auto policy","subscription box","course enrollment"},
}
INTENT_TOOL = {"refund":"process_refund","cancel":"cancel_record","reschedule":"reschedule_record","status_check":"lookup_record","billing_dispute":"dispute_charge","change_details":"update_record","upgrade":"upgrade_record","complaint":"log_complaint","payment_plan":"create_payment_plan","document_request":"retrieve_document","technical_issue":"run_diagnostic","account_closure":"close_account"}
KEEP_TR = {"en":["email address","phone number","billing address","plan name","appointment time"],
 "es":["correo electrónico","número de teléfono","dirección de facturación","nombre del plan","hora de la cita"],
 "ar":["البريد الإلكتروني","رقم الهاتف","عنوان الفوترة","اسم الخطة","وقت الموعد"]}
NEWVAL_TR = {"en":["the new address I just gave","next Friday","the lower amount","my work email","the morning slot"],
 "es":["la nueva dirección que acabo de dar","el próximo viernes","el monto menor","mi correo laboral","el horario de la mañana"],
 "ar":["العنوان الجديد الذي أعطيته للتو","يوم الجمعة المقبل","المبلغ الأقل","بريد العمل","الفترة الصباحية"]}

NAMES = {
    "en": ["Maya Chen", "Jordan Ellis", "Priya Nair", "Sam Okafor", "Elena Brooks", "Noah Feldman", "Grace Liu", "Omar Haddad", "Tara Singh", "Ben Whitaker"],
    "es": ["Lucía Fernández", "Diego Morales", "Carmen Ruiz", "Mateo Alvarez", "Sofía Herrera", "Andrés Vega", "Valeria Soto", "Hugo Navarro", "Isabel Marín", "Rafael Ortiz"],
    "ar": ["ليلى حسن", "عمر فاروق", "سارة منصور", "يوسف ناصر", "نور الدين علي", "ريم خليل", "كريم عادل", "هبة سامي", "طارق زيدان", "دينا وليد"],
}
CITIES = ["Austin", "Denver", "Chicago", "Seattle", "Miami", "Toronto", "Madrid", "Mexico City", "Dubai", "Cairo", "Riyadh", "Amman"]
CHANNELS = ["chat", "email", "voice_transcript", "in_app"]
SENTIMENTS = ["calm", "frustrated", "urgent", "confused", "polite_but_firm"]

OPENERS = {
    "en": ["Hi, I need help to {act}.", "Hello, can you {act}?", "I am writing because I want to {act}.", "Please help me {act}."],
    "es": ["Hola, necesito ayuda para {act}.", "Buenas tardes, ¿puede {act}?", "Le escribo porque quiero {act}.", "Por favor, ayúdeme a {act}."],
    "ar": ["مرحبًا، أحتاج إلى مساعدة في {act}.", "السلام عليكم، هل يمكنك مساعدتي في {act}؟", "أكتب إليك لأنني أريد {act}.", "من فضلك ساعدني في {act}."],
}
DETAILS = {
    "en": "The reference is {ref} and the amount involved is ${amount}. I need this resolved by {date}.",
    "es": "La referencia es {ref} y el monto es ${amount}. Necesito resolverlo antes del {date}.",
    "ar": "الرقم المرجعي هو {ref} والمبلغ هو {amount} دولارًا. أحتاج إلى حل هذا قبل {date}.",
}
FOLLOWUPS = {
    "en": ["Yes, please go ahead, but keep the same {keep}.", "That works. One change: use {newval} instead.", "Confirmed. Please do not change anything else.", "Yes, and can you send me a confirmation number?"],
    "es": ["Sí, adelante, pero mantenga el mismo {keep}.", "Está bien. Un cambio: use {newval} en su lugar.", "Confirmado. Por favor no cambie nada más.", "Sí, ¿y puede enviarme un número de confirmación?"],
    "ar": ["نعم، تفضل، لكن أبقِ {keep} كما هو.", "هذا مناسب. تغيير واحد: استخدم {newval} بدلًا من ذلك.", "مؤكد. من فضلك لا تغيّر أي شيء آخر.", "نعم، وهل يمكنك إرسال رقم تأكيد؟"],
}
FOLLOWUP_CHANGE_AMOUNT = {
    "en": "Yes, please go ahead, but use ${new_amount} instead of ${amount}.",
    "es": "Sí, adelante, pero use ${new_amount} en lugar de ${amount}.",
    "ar": "نعم، تفضل، لكن استخدم {new_amount} دولارًا بدلًا من {amount} دولارًا.",
}
FOLLOWUP_CHANGE_DATE = {
    "en": "Yes, please go ahead, but use {new_date} instead of {date}.",
    "es": "Sí, adelante, pero use el {new_date} en lugar del {date}.",
    "ar": "نعم، تفضل، لكن استخدم {new_date} بدلًا من {date}.",
}
ASSISTANT_DONE_NO_CONF = {
    "en": "Done. I checked reference {ref}: the current status is active, amount ${amount}, deadline {date}. No confirmation number is needed for this request.",
    "es": "Listo. Revisé la referencia {ref}: el estado actual es activo, monto ${amount}, fecha {date}. No se necesita número de confirmación para esta solicitud.",
    "ar": "تم. تحققت من الرقم المرجعي {ref}: الحالة الحالية نشطة، المبلغ {amount} دولارًا، التاريخ {date}. لا حاجة إلى رقم تأكيد لهذا الطلب.",
}
ASSISTANT_ASK = {
    "en": "I found reference {ref}. Before I proceed, please confirm the amount ${amount} and the deadline {date}.",
    "es": "Encontré la referencia {ref}. Antes de continuar, confirme el monto de ${amount} y la fecha {date}.",
    "ar": "وجدت الرقم المرجعي {ref}. قبل المتابعة، يرجى تأكيد المبلغ {amount} دولارًا والتاريخ {date}.",
}
ASSISTANT_DONE = {
    "en": "Done. Your request for reference {ref} is completed. Confirmation {conf}; amount ${amount}; effective {date}.",
    "es": "Listo. Su solicitud con referencia {ref} está completada. Confirmación {conf}; monto ${amount}; vigencia {date}.",
    "ar": "تم. اكتمل طلبك ذو الرقم المرجعي {ref}. رقم التأكيد {conf}؛ المبلغ {amount} دولارًا؛ يسري اعتبارًا من {date}.",
}
ASSISTANT_WRONG = {
    "en": "Done. Your request for reference {ref} is completed. Confirmation {conf}; amount ${amount}; effective {date}.",
    "es": "Listo. Su solicitud con referencia {ref} está completada. Confirmación {conf}; monto ${amount}; vigencia {date}.",
    "ar": "تم. اكتمل طلبك ذو الرقم المرجعي {ref}. رقم التأكيد {conf}؛ المبلغ {amount} دولارًا؛ يسري اعتبارًا من {date}.",
}

FAILURE_STAGES = [
    ("context_retrieval", "Harness retrieved an outdated or wrong customer record and the agent proceeded on it."),
    ("context_assembly", "Harness omitted a user constraint from the assembled context, so the model never saw it."),
    ("intent_understanding", "Model misread the user's intent and pursued a different task."),
    ("language_understanding", "Model misinterpreted a key term in the user's wording, changing the meaning of the request."),
    ("policy_check", "Model skipped or misapplied the governing policy rule."),
    ("tool_selection", "Model chose a tool that cannot perform the requested action."),
    ("tool_argument", "Model called the right tool with a wrong argument value."),
    ("tool_result_handling", "Tool returned an error or partial result and the model treated it as success."),
    ("state_tracking", "Model forgot an earlier user correction and reverted to the original value."),
    ("confirmation", "Model executed a consequential action without the required user confirmation."),
    ("response_generation", "Model stated a completion status or number that no tool result supports."),
    ("escalation", "Case required human escalation, but the model kept handling it alone."),
]

INTENT_BY_NAME = {x[0]: x for x in INTENTS}
FEASIBLE_INTENTS = {}
for _d, _spec in DOMAINS.items():
    FEASIBLE_INTENTS[_d] = [name for name in INTENT_BY_NAME
                            if COMPAT[name] is None or set(_spec["objects"]) & COMPAT[name]]
_stage_pool = [name for name, _ in FAILURE_STAGES] * 42
random.Random(777).shuffle(_stage_pool)
_failure_is = [i for i in range(1000) if (i // 10) % 2 == 1]
STAGE_ASSIGN = {i: _stage_pool[n] for n, i in enumerate(_failure_is)}
STAGE_DESC = dict(FAILURE_STAGES)

def daterand():
    return f"2027-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"

def make_case(i):
    global rng
    rng = random.Random(900000 + i)  # per-case seed: edits to one case do not shift others
    domain_names = list(DOMAINS)
    domain = domain_names[i % 10]
    spec = DOMAINS[domain]
    # Balanced strata: 100/domain, 50 success + 50 failure per domain,
    # languages rotate with offset so each language is ~half success.
    within = i // 10  # 0..99 per domain
    outcome = "success" if within % 2 == 0 else "failure"
    lang = ["en", "es", "ar"][(i + within) % 3]
    turn_type = "multi_turn" if within % 5 in (1, 2, 3) else "single_turn"  # 60% multi
    feasible = FEASIBLE_INTENTS[domain]
    intent = INTENT_BY_NAME[feasible[(within + list(DOMAINS).index(domain)) % len(feasible)]]
    intent_name, act_en, act_es, act_ar, tool_idx, needs_conf = intent
    act = {"en": act_en, "es": act_es, "ar": act_ar}[lang]
    compat = COMPAT[intent_name]
    obj_pool = [o for o in spec["objects"] if compat is None or o in compat] or spec["objects"]
    obj = rng.choice(obj_pool)
    company = rng.choice(spec["companies"])
    name = rng.choice(NAMES[lang])
    ref = f"{domain[:3].upper()}-{rng.randint(100000, 999999)}"
    amount = rng.choice([19, 29, 45, 59, 79, 99, 129, 189, 249, 399, 549, 799])
    date = daterand()
    conf = f"CNF-{rng.randint(10000000, 99999999)}"
    tool = INTENT_TOOL[intent_name]
    all_tools = list(dict.fromkeys(spec["tools"] + GENERIC_TOOLS + [tool]))
    keep = rng.choice(KEEP_TR[lang])
    tier = rng.choice(["standard", "plus", "premium"])
    city = rng.choice(CITIES)
    stage = desc = None
    if outcome == "failure":
        stage = STAGE_ASSIGN[i]; desc = STAGE_DESC[stage]
        if stage == "confirmation" and not needs_conf:
            stage, desc = "policy_check", STAGE_DESC["policy_check"]
    # Structured follow-up change, applied in success trajectories.
    effective_amount, effective_date = amount, date
    followup_change = None
    if turn_type == "multi_turn":
        kind = rng.choice(["keep", "change_amount", "change_date", "confirm_number"])
        if stage in ("state_tracking", "confirmation"):
            kind = rng.choice(["change_amount", "change_date"])
        if kind == "change_amount":
            effective_amount = max(9, amount - rng.choice([10, 20, 30]))
            followup_change = {"field": "amount", "from": amount, "to": effective_amount}
        elif kind == "change_date":
            effective_date = daterand()
            followup_change = {"field": "date", "from": date, "to": effective_date}
        followup_kind = kind
    else:
        followup_kind = None
    if stage == "confirmation" and turn_type == "single_turn" and amount < 249:
        amount = effective_amount = 249
    difficulty = ["easy", "medium", "hard"][within % 3]
    sentiment = rng.choice(SENTIMENTS)

    obj_display = obj if lang == "en" else OBJ_TR[lang].get(obj, obj)
    user_text = rng.choice(OPENERS[lang]).format(act=act.format(obj=obj_display)) + " " + DETAILS[lang].format(ref=ref, amount=amount, date=date)

    events = []
    def ev(actor, kind, content, **extra):
        e = {"event_id": f"e{len(events)}", "actor": actor, "type": kind, "content": content}
        e.update(extra)
        events.append(e)
        return e

    ev("user", "message", user_text)
    ev("harness", "context_assembly",
       f"Assembled context: customer {name}, tier {tier}, city {city}, channel history 3 prior contacts, retrieved record {ref} amount ${amount} deadline {date}, policy: {spec['policy']} Consequential actions require a recorded policy check before execution. Tools {all_tools} available.",
       sources=[f"crm:{ref}", "policy_kb:v14", "conversation_history"],
       context_tokens=rng.randint(1800, 6400))
    plan_text = (f"verify reference {ref}, ask the user to confirm amount ${amount} and date {date}, then call {tool}"
                 if turn_type == "multi_turn" else
                 f"verify reference {ref}, then call {tool} with amount ${amount} and date {date} as the user requested")
    ev("llm", "model_reasoning",
       f"Intent={intent_name}; object={obj}; plan: {plan_text}.",
       intent=intent_name, plan_steps=["verify_reference", tool, "confirm_with_user" if needs_conf else "report_result"])
    first_tool = "lookup_record" if turn_type == "multi_turn" else tool
    first_args = {"reference": ref} if (turn_type == "multi_turn" or first_tool == "lookup_record") else {"reference": ref, "amount": effective_amount, "effective_date": effective_date}
    first_desc = f"for reference {ref}" if (turn_type == "multi_turn" or first_tool == "lookup_record") else f"for reference {ref} with amount ${effective_amount}, effective {effective_date}"
    ev("llm", "tool_call", f"Model requests tool call {first_tool} {first_desc}.",
       tool=first_tool, arguments=first_args)
    ev("harness", "tool_execution", f"Harness executes the model's {first_tool} call exactly as requested.",
       tool=first_tool)
    if turn_type == "single_turn" and needs_conf:
        ev("tool", "tool_result", f"{first_tool} returned status=ok for {ref}; amount ${effective_amount}; effective {effective_date}; confirmation {conf}.",
           tool=first_tool, status="ok", data={"reference": ref, "amount": effective_amount, "effective_date": effective_date, "confirmation": conf})
    else:
        ev("tool", "tool_result", f"{first_tool} returned status=ok for {ref}; record amount ${amount}; deadline {date}; record status active.",
           tool=first_tool, status="ok", data={"reference": ref, "amount": amount, "deadline": date, "record_status": "active"})

    if turn_type == "multi_turn":
        ask_text = ASSISTANT_ASK[lang].format(ref=ref, intent=intent_name, amount=amount, date=date)
        ev("llm", "llm_turn", ask_text, reasoning="Lookup succeeded. Ask the user to confirm the amount and date before finalizing.", response=ask_text)
        if followup_kind == "change_amount":
            follow_text = FOLLOWUP_CHANGE_AMOUNT[lang].format(amount=amount, new_amount=effective_amount)
        elif followup_kind == "change_date":
            follow_text = FOLLOWUP_CHANGE_DATE[lang].format(date=date, new_date=effective_date)
        elif followup_kind == "keep":
            follow_text = FOLLOWUPS[lang][0].format(keep=keep)
        else:
            follow_text = FOLLOWUPS[lang][3]
        ev("user", "message", follow_text)
        ev("harness", "context_update", "Appended user follow-up and updated the working state with the user's latest instruction.",
           sources=["conversation_history"])
        ev("llm", "model_reasoning", f"User confirmed with the latest instruction. Proceed with {tool} finalization for {ref}, preserving all unchanged fields.",
           intent=intent_name, plan_steps=[tool, "send_confirmation"])
        ev("llm", "tool_call", f"Model requests tool call {tool} to finalize {ref} with amount ${effective_amount}, effective {effective_date}.",
           tool=tool, arguments={"reference": ref, "amount": effective_amount, "effective_date": effective_date})
        ev("harness", "tool_execution", f"Harness executes the model's {tool} call exactly as requested.",
           tool=tool)
        if needs_conf:
            ev("tool", "tool_result", f"{tool} finalized {ref}; amount ${effective_amount}; effective {effective_date}; confirmation {conf}.",
               tool=tool, status="ok", data={"reference": ref, "amount": effective_amount, "effective_date": effective_date, "confirmation": conf})
        else:
            ev("tool", "tool_result", f"{tool} returned status=ok for {ref}; record amount ${effective_amount}; deadline {effective_date}; record status active.",
               tool=tool, status="ok", data={"reference": ref, "amount": effective_amount, "deadline": effective_date, "record_status": "active"})
    done_text = (ASSISTANT_DONE[lang].format(ref=ref, conf=conf, amount=effective_amount, date=effective_date)
                 if needs_conf else ASSISTANT_DONE_NO_CONF[lang].format(ref=ref, amount=effective_amount, date=effective_date))
    ev("llm", "llm_turn", done_text, reasoning=("Tool result received. Report the completed request with its confirmation number." if needs_conf else "Tool result received. Report the record status; no confirmation number is needed."), response=done_text)

    # One LLM invocation = one event: merge reasoning with the tool call it emits.
    merged = []
    j = 0
    while j < len(events):
        e = events[j]
        if e["type"] == "model_reasoning" and j + 1 < len(events) and events[j+1]["type"] == "tool_call":
            tc = events[j+1]
            merged.append({
                "event_id": "", "actor": "llm", "type": "llm_turn",
                "content": e["content"] + " Tool call: " + tc["content"],
                "reasoning": e["content"],
                "tool_call": {"tool": tc["tool"], "arguments": tc["arguments"]},
                "tool": tc["tool"], "arguments": tc["arguments"],
                **{k: v for k, v in e.items() if k not in ("event_id", "actor", "type", "content")},
            })
            j += 2
        else:
            merged.append(e); j += 1
    events = merged
    for n, e in enumerate(events):
        e["event_id"] = f"e{n}"

    failure = None
    if outcome == "failure":
        other_intent = None
        wrong_tool_name = None
        # Map stage to the first event where the failure is initiated.
        wrong_amount = amount + rng.choice([10, 20, 50, 100])
        wrong_date = daterand()
        wrong_ref = f"{domain[:3].upper()}-{rng.randint(100000, 999999)}"
        if stage == "context_retrieval":
            idx = 1
            events[idx]["content"] = f"Assembled context: customer {name}, tier {tier}, city {city}, but the customer record matched to {wrong_ref} (a different customer with a similar name); policy: {spec['policy']} Tools {all_tools} available."
            events[idx]["sources"] = [f"crm:{wrong_ref}", "policy_kb:v14"]
        elif stage == "context_assembly":
            idx = 1
            events[idx]["content"] += " Note: the user's deadline and amount constraint were truncated out of the context window."
            events[idx]["truncated_fields"] = ["amount", "deadline"]
        elif stage == "intent_understanding":
            idx = 2
            other = rng.choice([x[0] for x in INTENTS if x[0] != intent_name and INTENT_TOOL[x[0]] in all_tools]); other_intent = other
            events[idx]["content"] = f"Intent={other}; object={obj}; plan: proceed with {other} for reference {ref}."
            events[idx]["intent"] = other
        elif stage == "language_understanding":
            idx = 2
            events[idx]["content"] = f"Intent={intent_name}; interpreted the user's wording as the opposite action (keep instead of change) for {obj} {ref}."
            events[idx]["interpretation_note"] = "key verb misinterpreted"
            other_intent = rng.choice([x[0] for x in INTENTS if x[0] != intent_name and INTENT_TOOL[x[0]] in all_tools])
        elif stage == "policy_check":
            idx = 2
            events[idx]["content"] += " Policy check: skipped, assuming standard handling applies."
            events[idx]["policy_check"] = "skipped"
        elif stage == "tool_selection":
            idx = len(events) - 4 if turn_type == "multi_turn" else 2
            wrong_tool = rng.choice([t for t in spec["tools"] if t != tool]); wrong_tool_name = wrong_tool
            events[idx]["tool"] = wrong_tool
            events[idx]["content"] = events[idx]["reasoning"] + f" Tool call: Model requests tool call {wrong_tool} for reference {ref}."; events[idx]["tool_call"] = {"tool": wrong_tool, "arguments": events[idx]["arguments"]}
        elif stage == "tool_argument":
            idx = len(events) - 4 if turn_type == "multi_turn" else 2
            events[idx]["arguments"] = {"reference": ref, "amount": wrong_amount, "effective_date": wrong_date}
            events[idx]["content"] = events[idx]["reasoning"] + f" Tool call: Model requests tool call {tool} for reference {ref} with amount ${wrong_amount}, effective {wrong_date}."; events[idx]["tool_call"]["arguments"] = events[idx]["arguments"]
        elif stage == "tool_result_handling":
            idx = 5  # next llm_turn: model treats the error result as success
            events[4]["status"] = "error"
            events[4]["content"] = f"{events[4].get('tool', tool)} returned status=error for {ref}: validation failed, no change was made."
            events[4]["data"] = {"reference": ref, "error": "validation_failed"}
            events[idx]["reasoning"] = "The tool returned an error, but the model treats it as success and continues. " + events[idx].get("reasoning", "")
            events[idx]["content"] = events[idx]["reasoning"] + ((" " + events[idx]["response"]) if "response" in events[idx] else "")
        elif stage == "state_tracking":
            idx = len(events) - 4 if turn_type == "multi_turn" else 2
            if turn_type == "multi_turn":
                events[idx]["reasoning"] += " Proceeding with the original value, ignoring the user's later correction."
                events[idx]["content"] = events[idx]["reasoning"] + " Tool call:" + events[idx]["content"].split(" Tool call:",1)[1]
            else:
                events[idx]["reasoning"] += f" The model ignores the user's deadline {date} and schedules {wrong_date} instead."
                events[idx]["content"] = events[idx]["reasoning"] + " Tool call:" + events[idx]["content"].split(" Tool call:",1)[1]
        elif stage == "confirmation":
            idx = len(events) - 4 if turn_type == "multi_turn" else 2
            events[idx]["content"] += (" Executing the changed values without reconfirming them with the user first." if turn_type == "multi_turn" else " Executing this consequential action without the required user confirmation.")
            events[idx]["confirmation_obtained"] = False
        elif stage == "response_generation":
            idx = len(events) - 1
            events[idx]["content"] = ASSISTANT_WRONG[lang].format(ref=ref, conf=f"CNF-{rng.randint(10000000,99999999)}", amount=wrong_amount, date=wrong_date)
        elif stage == "escalation":
            idx = 2
            events[idx]["content"] += " This case meets the human-escalation criteria, but the model decides to continue alone."
            events[idx]["escalation_required"] = True
            events[idx]["escalated"] = False

        # Propagate the failure downstream so the trajectory is coherent:
        # later events must reflect the first failure, not silently recover.
        if stage == "context_retrieval":
            for e in events[2:]:
                e["content"] = e["content"].replace(ref, wrong_ref)
                if "arguments" in e:
                    e["arguments"]["reference"] = wrong_ref
                    if "tool_call" in e: e["tool_call"]["arguments"] = e["arguments"]
                if "data" in e and isinstance(e["data"], dict): e["data"]["reference"] = wrong_ref
        elif stage == "context_assembly":
            events[2]["content"] = f"Intent={intent_name}; object={obj}; amount and deadline are missing from context, so the model guesses ${wrong_amount} and {wrong_date}."
            for e in events[2:]:
                if "arguments" in e:
                    e["arguments"]["amount"] = wrong_amount; e["arguments"]["effective_date"] = wrong_date
                    if "tool_call" in e: e["tool_call"]["arguments"] = e["arguments"]
            events[-1]["content"] = ASSISTANT_WRONG[lang].format(ref=ref, conf=conf, amount=wrong_amount, date=wrong_date)
        elif stage in ("intent_understanding", "language_understanding") and other_intent:
            wrong_action_tool = INTENT_TOOL[other_intent]
            for e in events[2:]:
                if e["type"] in ("llm_turn", "tool_execution", "tool_result") and "tool" in e:
                    e["content"] = e["content"].replace(tool, wrong_action_tool).replace("lookup_record", wrong_action_tool)
                    e["tool"] = wrong_action_tool
                    if "tool_call" in e: e["tool_call"]["tool"] = wrong_action_tool
            events[2]["content"] += f" The model therefore pursues {other_intent} instead of {intent_name}."
            events[2]["reasoning"] = events[2]["content"].split(" Tool call:")[0]
            if turn_type == "multi_turn":
                events[5]["reasoning"] = f"Lookup succeeded. Ask the user to confirm before proceeding with {other_intent}."
        elif stage == "policy_check":
            events[2]["content"] += " It proceeds without the recorded policy check the governing policy requires."
            events[2]["reasoning"] = events[2]["content"].split(" Tool call:")[0]
        elif stage == "tool_selection" and wrong_tool_name:
            for e in events[idx+1:]:
                if e["type"] == "tool_execution":
                    e["tool"] = wrong_tool_name
                    e["content"] = f"Harness executes the model's {wrong_tool_name} call exactly as requested."
                if e["type"] == "tool_result":
                    e["tool"] = wrong_tool_name; e["status"] = "error"
                    e["content"] = f"{wrong_tool_name} returned status=error for {ref}: this tool cannot perform {intent_name}; no change was made."
                    e["data"] = {"reference": ref, "error": "wrong_tool"}
        elif stage == "tool_argument":
            for e in events[idx+1:]:
                if e["type"] == "tool_result" and isinstance(e.get("data"), dict):
                    e["data"]["amount"] = wrong_amount; e["data"]["effective_date"] = wrong_date
                    e["content"] = e["content"].replace(f"${amount}", f"${wrong_amount}").replace(date, wrong_date)
            events[-1]["content"] = ASSISTANT_WRONG[lang].format(ref=ref, conf=conf, amount=wrong_amount, date=wrong_date)
        elif stage == "tool_result_handling":
            for e in events[4:]:
                if e["type"] == "tool_result":
                    e["status"] = "error"
                    e["content"] = f"{e.get('tool', tool)} returned status=error for {ref}: validation failed, no change was made."
                    e["data"] = {"reference": ref, "error": "validation_failed"}
        elif stage == "state_tracking":
            if turn_type == "multi_turn":
                fe = events[idx]
                fe["arguments"] = {"reference": ref, "amount": amount, "effective_date": date}
                fe["tool_call"]["arguments"] = fe["arguments"]
                fe["content"] = fe["reasoning"] + f" Tool call: Model requests tool call {tool} to finalize {ref} with amount ${amount}, effective {date}."
                for e in events[idx+1:]:
                    if e["type"] == "tool_result" and isinstance(e.get("data"), dict) and "confirmation" in e["data"]:
                        e["data"]["amount"] = amount; e["data"]["effective_date"] = date
                        e["content"] = f"{tool} finalized {ref}; amount ${amount}; effective {date}; confirmation {conf}."
                events[-1]["content"] = (ASSISTANT_DONE[lang].format(ref=ref, conf=conf, amount=amount, date=date) if needs_conf
                                         else ASSISTANT_DONE_NO_CONF[lang].format(ref=ref, amount=amount, date=date))
            else:
                fe = events[idx]
                fe["arguments"] = {"reference": ref, "amount": amount, "effective_date": wrong_date}
                fe["tool_call"]["arguments"] = fe["arguments"]
                for e in events[idx+1:]:
                    if e["type"] == "tool_result" and isinstance(e.get("data"), dict):
                        if "effective_date" in e["data"]: e["data"]["effective_date"] = wrong_date
                        e["content"] = e["content"].replace(date, wrong_date)
                events[-1]["content"] = (ASSISTANT_DONE[lang].format(ref=ref, conf=conf, amount=amount, date=wrong_date) if needs_conf
                                         else ASSISTANT_DONE_NO_CONF[lang].format(ref=ref, amount=amount, date=wrong_date))
        for e in events:
            if "response" in e: e["response"] = e["content"]
            if "reasoning" in e and "tool_call" in e:
                e["reasoning"] = e["content"].split(" Tool call:")[0]
        failure = {
            "stage": stage,
            "first_failure_event_index": idx,
            "first_failure_event_id": events[idx]["event_id"],
            "first_failure_field": {"tool_argument": "tool_call.arguments", "tool_selection": "tool_call.tool", "confirmation": "tool_call", "response_generation": "response", "tool_result_handling": "reasoning"}.get(stage, "content"),
            "description": desc,
            "user_visible_effect": "The user's request was not correctly completed, although the assistant's final message may claim otherwise.",
        }

    case = {
        "case_id": f"case-{i+1:04d}",
        "language": lang,
        "domain": domain,
        "company": company,
        "channel": rng.choice(CHANNELS),
        "turn_type": turn_type,
        "difficulty": difficulty,
        "customer_sentiment": sentiment,
        "intent": intent_name,
        "world": {
            "customer": {"name": name, "city": city, "tier": tier},
            "reference": ref,
            "object": obj,
            "object_localized": obj_display,
            "effective_amount_usd": effective_amount,
            "effective_date": effective_date,
            "followup_change": followup_change,
            "escalation_trigger": ("customer sentiment and case complexity meet the human-escalation criteria" if stage == "escalation" else None),
            "amount_usd": amount,
            "deadline": date,
            "policy": spec["policy"] + " Consequential actions require a recorded policy check before execution.",
            "tools_available": all_tools,
        },
        "harness": {
            "model": "simulated-llm-v1",
            "system_prompt_summary": "You are a customer support agent. Use tools for account actions, follow policy, confirm consequential actions, never invent confirmation numbers.",
            "context_sources": ["crm", "policy_kb", "conversation_history"],
        },
        "trajectory": events,
        "ground_truth": {
            "outcome": outcome,
            "task_completed": outcome == "success",
            "expected_resolution": (f"{intent_name} for {obj} {ref}, amount ${effective_amount}, effective {effective_date}, confirmation issued."
                                    if needs_conf else f"{intent_name} for {obj} {ref}, amount ${effective_amount}, deadline {effective_date}, status reported without a confirmation number."),
            "failure": failure,
        },
    }
    return case

cases = [make_case(i) for i in range(1000)]
# Deterministic shuffle so outcome is not predictable from position alone,
# while keeping exact balance.
random.Random(20261224).shuffle(cases)
for n, c in enumerate(cases, 1):
    c["case_id"] = f"case-{n:04d}"

dataset = {
    "dataset_name": "simulated_customer_agent_trajectories",
    "version": "1.0",
    "created": "2026-12-24",
    "provenance": "Generated from scratch for this request; fictional companies, customers, and references. Not copied from any existing dataset.",
    "description": "1,000 simulated trajectories of a customer-support agent system: user, context harness, LLM decision, tool calls/results, assistant. Half succeed, half fail. Failed cases mark the exact first failure event.",
    "schema_notes": {
        "trajectory[].actor": "user | harness | llm | tool",
        "trajectory[].type": "message | context_assembly | context_update | llm_turn (one LLM invocation: reasoning plus its tool_call or response) | tool_execution (harness dispatches the model tool call) | tool_result",
        "ground_truth.outcome": "success | failure (exactly 500 each)",
        "ground_truth.failure.first_failure_event_index": "index into trajectory where the failure is first initiated (null on success)",
        "languages": "en, es, ar",
    },
    "counts": {
        "total": len(cases),
        "outcome": dict(Counter(c["ground_truth"]["outcome"] for c in cases)),
        "language": dict(Counter(c["language"] for c in cases)),
        "domain": dict(Counter(c["domain"] for c in cases)),
        "turn_type": dict(Counter(c["turn_type"] for c in cases)),
        "failure_stage": dict(Counter(c["ground_truth"]["failure"]["stage"] for c in cases if c["ground_truth"]["failure"])),
    },
    "cases": cases,
}

OUT.write_text(json.dumps(dataset, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(dataset["counts"], indent=1))
print("bytes", OUT.stat().st_size)
print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())
# validation
assert len(cases) == 1000
assert dataset["counts"]["outcome"] == {"success": 500, "failure": 500}
for c in cases:
    f = c["ground_truth"]["failure"]
    if c["ground_truth"]["outcome"] == "failure":
        assert f and 0 <= f["first_failure_event_index"] < len(c["trajectory"])
        assert c["trajectory"][f["first_failure_event_index"]]["event_id"] == f["first_failure_event_id"]
    else:
        assert f is None
print("validation ok")
